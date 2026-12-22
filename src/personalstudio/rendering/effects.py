"""Finite CPU Skia operations. No project string enters a shader source."""

from functools import lru_cache
from random import Random

import skia as sk

from personalstudio.scene.motion import cubic

B = sk.BlendMode
BLEND = dict(
    normal=B.kSrcOver,
    multiply=B.kMultiply,
    screen=B.kScreen,
    overlay=B.kOverlay,
    soft_light=B.kSoftLight,
    darken=B.kDarken,
    lighten=B.kLighten,
    add=B.kPlus,
    difference=B.kDifference,
)
CLEAR = sk.TileMode.kDecal
CLAMP = sk.TileMode.kClamp
LINEAR = sk.SamplingOptions(sk.FilterMode.kLinear)
HEADER = """
uniform shader src;
uniform shader aux;
uniform float4 frame; // width, height, band origin, linear flag
uniform float4 tint;  // linear and strength
uniform float4 opt;
float3 decode(float3 c){
    if(frame.w>0.)return c;
    return mix(c/12.92,pow((c+.055)/1.055,float3(2.4)),step(.04045,c));
}
float3 encode(float3 c){
    c=clamp(c,0.,1.);
    if(frame.w>0.)return c;
    return mix(c*12.92,1.055*pow(c,float3(1./2.4))-.055,step(.0031308,c));
}
float hash(float2 q){
    float3 v=fract(q.xyx*float3(.1031,.103,.0973)+opt.x);
    v+=dot(v,v.yzx+33.33);
    return fract((v.x+v.y)*v.z);
}
half4 main(float2 p){
    float4 s=src.eval(p);
    float a=s.a;
    float3 c=decode(s.rgb/max(a,.00001));
    float2 px=p+float2(0,frame.z);
    float2 d=(px-frame.xy*opt.xy)/frame.x;
    float m=tint.a;
"""
END = "return half4(encode(c)*a,a);}"
FOCUS = "float v=max(0.,1.-dot(d,d)/(opt.z*opt.z));v=v*v*(3.-2.*v);"
BEAM = "float v=max(0.,1.-abs(d.x+d.y*opt.w)/opt.z);v=v*v*(3.-2.*v);"
BODY = {
    "spot": FOCUS + "c*=1.+tint.rgb*m*v;",
    "sweep": BEAM + "c+=tint.rgb*m*v*(.04+.65*c);",
    "leak": FOCUS + "c+=tint.rgb*m*v*.18;",
    "vignette": FOCUS + "c*=1.-m*(1.-v);",
    "haze": "c=mix(c,tint.rgb,m);",
    "rim": "float v=src.eval(p-float2(opt.z,opt.z*opt.w)).a;c+=tint.rgb*m*max(0.,a-v);",
    "grain": "c*=1.+m*(hash(floor(px))-.5)*2.;",
    "paper": "c*=1.+m*(hash(floor(px))+.6*hash(floor(px/float2(7.,1.5)))-.8);",
    "extract": """
float l=dot(c,float3(.2126,.7152,.0722));
float w=opt.y>0.?smoothstep(opt.x-opt.y,opt.x+opt.y,l):step(opt.x,l);
return half4(c*a,a)*(w*m);
""",
    "bloom": """
float4 g=aux.eval(p);
float alpha=a+(1.-a)*g.a;
return half4(encode((a*c+g.rgb)/max(alpha,.00001))*alpha,alpha);
""",
    "mask": """
float u=opt.x>0.?dot(c,float3(.2126,.7152,.0722))*a:a;
return half4(u);
""",
    "matte": """
float u=aux.eval(p).a;
if(opt.x>0.)u=1.-u;
return s*smoothstep(u-.04,u+.04,m*1.1-.05);
""",
    "directional": """
float q=px.x/frame.x;
if(opt.x>0.)q=1.-q;
return s*smoothstep(q-.065,q+.065,m*1.14-.07);
""",
}


@lru_cache(maxsize=24)
def program(kind):
    body = BODY[kind]
    return sk.RuntimeEffect.MakeForShader(HEADER + body + ("}" if "return " in body else END))


def color(value, linear=True):
    rgb = [x / 255 for x in bytes.fromhex(value[1:])]
    if linear:
        return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb]
    return rgb


def progress(ramp, frame):
    if not ramp:
        return 1.0
    t = cubic((420, 0, 580, 1000), (frame - ramp.start) / (ramp.end - ramp.start))
    return (ramp.initial + t * (ramp.final - ramp.initial)) / 1000


def isolate(surface, canvas=None):
    out = sk.Surface.MakeRaster(surface.imageInfo())
    c = out.getCanvas()
    c.clear(sk.ColorTRANSPARENT)
    if canvas is not None:
        c.setMatrix(canvas.getTotalMatrix())
    return out


def shader(
    surface, kind, frame, amount=1.0, rgb=(1.0, 1.0, 1.0), opt=(0.0, 0.0, 0.0, 0.0), aux=None
):
    builder = sk.RuntimeShaderBuilder(program(kind))
    for key, v in (("frame", frame), ("opt", opt), ("tint", [*rgb, amount])):
        builder.setUniform(key, list(map(float, v)))
    for key, v in (("src", surface), ("aux", aux or surface)):
        builder.setChild(
            key,
            v.makeImageSnapshot().makeShader(CLEAR, CLEAR, sk.SamplingOptions())
            if kind == "rim"
            else v.makeImageSnapshot().makeShader(),
        )
    out = isolate(surface)
    out.getCanvas().drawPaint(sk.Paint(Shader=builder.makeShader(), BlendMode=B.kSrc))
    return out


def filtered(surface, image_filter):
    out = isolate(surface)
    out.getCanvas().drawImage(
        surface.makeImageSnapshot(), 0, 0, sk.SamplingOptions(), sk.Paint(ImageFilter=image_filter)
    )
    return out


def blur(surface, sigma, edge="clear"):
    if sigma < 0.01:
        return surface
    return filtered(
        surface, sk.ImageFilters.Blur(sigma, sigma, CLAMP if edge == "clamp" else CLEAR)
    )


def coverage(surface, layer, s, images, frame, scale):
    spec = layer.coverage
    mask = isolate(surface, surface.getCanvas())
    c = mask.getCanvas()
    a, b, d, e, x, y = [v / 1e6 for v in s.mask_matrix]
    c.concat(sk.Matrix.MakeAll(a, d, x, b, e, y, 0, 0, 1))
    if layer.matte:
        c.drawPaint(sk.Paint(Shader=images[layer.matte].makeShader(CLEAR, CLEAR, LINEAR)))
    else:
        fn = c.drawOval if spec.mode == "ellipse" else c.drawRect
        fn(sk.Rect.MakeWH(*spec.size), sk.Paint(Color=sk.ColorWHITE, AntiAlias=True))
    if spec.mode == "luminance":
        mask = shader(mask, "mask", frame, opt=(1, 0, 0, 0))
    return blur(mask, spec.feather * scale)


def constrain(surface, mask, invert):
    c = surface.getCanvas()
    c.resetMatrix()
    c.drawImage(
        mask.makeImageSnapshot(),
        0,
        0,
        sk.SamplingOptions(),
        sk.Paint(BlendMode=B.kDstOut if invert else B.kDstIn),
    )


def process(surface, e, layer, time, frame, scale):
    if not e.enabled or not e.amount:
        return surface
    k = e.kind
    t = progress(e.ramp, time)
    m = e.amount / 1000 * (1 if getattr(e, "to", None) else t)
    if not m:
        return surface
    w, h, y, linear = frame
    distance = layer.finish.distance / 1000
    if k == "shadow":
        x, dy = e.offset
        rgb = color(e.color, linear)
        ink = sk.ColorSetARGB(round(m * 255), *(round(c * 255) for c in rgb))
        return filtered(
            surface,
            sk.ImageFilters.DropShadow(
                x * scale, dy * scale, e.sigma * scale, e.sigma * scale, ink
            ),
        )
    if k in ("blur", "defocus"):
        return blur(surface, scale * e.sigma * m * (distance if k == "defocus" else 1), e.edge)
    if k == "bloom":
        signal = shader(surface, "extract", frame, m, opt=(e.threshold / 1000, e.knee / 1000, 0, 0))
        return shader(surface, k, frame, aux=blur(signal, e.sigma * scale))
    if k in ("grain", "paper"):
        seed = (e.seed + (time if k == "grain" else 0)) % 65536
        return shader(surface, k, frame, m, opt=(seed * 0.618034 % 1, 0, 0, 0))
    rgb = color(e.color)
    if k == "dust":
        rng = Random(e.seed)
        c = surface.getCanvas()
        c.resetMatrix()
        paint = sk.Paint(AntiAlias=True)
        for _ in range(e.count):
            x0, y0, size, speed = [rng.random() for _ in range(4)]
            x = (x0 + 0.00026 * time) % 1
            z = (y0 - (0.00023 + 0.00065 * speed) * time) % 1
            fade = min(1, x * 30, (1 - x) * 30, z * 30, (1 - z) * 30)
            paint.setColor4f(sk.Color4f(*color(e.color, linear), m * fade * (0.4 + 0.6 * size)))
            c.drawCircle(x * w, z * h - y, (0.25 + 0.75 * size) * e.radius * scale, paint)
        return surface
    x, z = e.center
    if e.to:
        x += t * (e.to[0] - x)
        z += t * (e.to[1] - z)
    return shader(
        surface,
        k,
        frame,
        m,
        rgb,
        (x / 1000, z / 1000, 2 * scale if k == "rim" else e.width / 1000, e.tilt / 1000),
    )


class StampCache:
    """One worker, one plan. Retain at most the last filtered image per plane and strip."""

    def __init__(self):
        self.entries = {}
        self.size = self.hits = self.misses = 0

    def filter(self, slot, matrix, surface, apply):
        if slot in self.entries:
            prior, image = self.entries[slot]
            if prior == matrix:
                self.hits += 1
                return image
        self.misses += 1
        result = apply()
        size = result.imageInfo().computeMinByteSize()
        if slot in self.entries or self.size + size <= 40 * 1024**2:
            if slot not in self.entries:
                self.size += size
            self.entries[slot] = (matrix, result)
        return result


def composite(canvas, surface, layer, s, images, p, offset, index):
    w, h = p.resolution.width, p.resolution.height
    frame = (w, h, offset, p.linear)
    scale = w / p.canvas.width
    f = layer.finish
    tr = f.transition
    alpha = s.opacity / 1e6
    time = s.local_frame
    matte = coverage(surface, layer, s, images, frame, scale) if layer.coverage else None
    reveal = tr and tr.kind == "matte"
    if matte and not reveal and f.matte_stage == "before":
        constrain(surface, matte, layer.coverage.inverted)
    cache = images.get(None)
    if (
        cache is not None
        and layer.kind == "image"
        and not tr
        and not matte
        and all(e.kind not in ("grain", "dust") and not e.ramp for e in f.stack)
    ):

        def apply():
            result = surface
            for e in f.stack:
                result = process(result, e, layer, time, frame, scale)
            return result.makeImageSnapshot()

        image = cache.filter((index, offset), tuple(canvas.getTotalMatrix().get9()), surface, apply)
    else:
        for e in f.stack:
            surface = process(surface, e, layer, time, frame, scale)
        if tr:
            u = progress(tr.timing, time)
            if not u:
                return
            if u < 1:
                if tr.kind in ("matte", "directional"):
                    invert = tr.reverse ^ bool(reveal and layer.coverage.inverted)
                    surface = shader(surface, tr.kind, frame, u, opt=(invert, 0, 0, 0), aux=matte)
                else:
                    alpha *= u
                    if tr.kind in ("depth", "focus"):
                        strength = 1 if tr.kind == "focus" else (0.25 + 0.75 * f.distance / 1000)
                        surface = blur(surface, (1 - u) * 8 * scale * strength, "clamp")
                    if tr.kind == "light":
                        surface = shader(
                            surface,
                            "sweep",
                            frame,
                            0.8 * u * (1 - u),
                            color("#ffe1a2"),
                            ((1 - u if tr.reverse else u) * 1.4 - 0.2, 0.5, 0.15, 0.28),
                        )
        if matte and not reveal and f.matte_stage == "after":
            constrain(surface, matte, layer.coverage.inverted)
        image = surface.makeImageSnapshot()
    canvas.resetMatrix()
    paint = sk.Paint(BlendMode=BLEND[layer.blend])
    paint.setAlphaf(alpha)
    canvas.drawImage(image, 0, 0, sk.SamplingOptions(), paint)

import React, { useState, useEffect } from 'react';
import {
  delayRender,
  continueRender,
  cancelRender,
  AbsoluteFill,
  Composition,
  Img,
  registerRoot,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import type { Display, Plane, Sample } from './display.js';

const loaded = new Map<string, Promise<FontFace>>();
function font(l: Plane) {
  const name = 'Face' + l.file!.split('.')[0];
  if (!loaded.has(name)) {
    const face = new FontFace(name, 'url(' + staticFile(l.file!) + ')', {
      weight: String(l.text!.weight),
    });
    loaded.set(
      name,
      face.load().then((f) => {
        document.fonts.add(f);
        return f;
      }),
    );
  }
  return loaded.get(name)!;
}
const Label: React.FC<{ l: Plane }> = ({ l }) => {
  if (l.text?.typeset != null) throw Error('Shaped text requires the Skia worker');
  const [handle] = useState(() => delayRender('Local font'));
  useEffect(() => {
    font(l)
      .then(() => continueRender(handle))
      .catch(cancelRender);
  }, [l, handle]);
  const t = l.text!;
  return (
    <div
      style={{
        fontFamily: 'Face' + l.file!.split('.')[0],
        fontSize: t.size,
        fontWeight: t.weight,
        letterSpacing: t.tracking,
        textAlign: t.align,
        lineHeight: t.line_height + 'px',
        width: t.box[0],
        height: t.box[1],
        whiteSpace: 'pre',
        overflow: 'hidden',
        color: t.fill,
        fontSynthesis: 'none',
      }}
    >
      {t.content}
    </div>
  );
};
const Primitive: React.FC<{ layer: Plane }> = ({ layer: l }) => {
  if (l.kind === 'image')
    return <Img src={staticFile(l.file!)} style={{ display: 'block', maxWidth: 'none' }} />;
  if (l.kind === 'group') return null;
  if (l.kind === 'text') return <Label l={l} />;
  return (
    <div
      style={{
        width: l.size[0],
        height: l.size[1],
        backgroundColor: l.fill!,
        borderRadius: l.kind === 'ellipse' ? '50%' : 0,
      }}
    />
  );
};

const Layer: React.FC<{ item: Plane; state: Sample; children: React.ReactNode }> = ({
  item,
  state,
  children,
}) => {
  const m = state.matrix.map((v) => v / 1e6);
  const [x, y, w, h] = state.clip ?? ([0, 0, 0, 0] as const);
  const clipPath = state.clip
    ? 'polygon(' +
      [
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]
        .map((pt) => pt.join('px ') + 'px')
        .join(',') +
      ')'
    : undefined;
  return (
    <div
      style={{
        clipPath,
        // Preserve the complete native matte, including pixels below a landscape canvas.
        // The service caps each matte axis at 1920. Clip oversized children explicitly.
        width: item.matte ? 1920 : item.size[0],
        height: item.matte ? 1920 : item.size[1],
        overflow: item.matte ? 'hidden' : undefined,
        maskImage: item.matte ? 'url(' + staticFile(item.matte) + ')' : undefined,
        maskClip: 'border-box',
        maskRepeat: 'no-repeat',
        position: 'absolute',
        left: 0,
        top: 0,
        transformOrigin: '0 0',
        transform: 'matrix(' + m.join(',') + ')',
        opacity: state.opacity / 1e6,
      }}
    >
      {item.matte ? (
        <Img src={staticFile(item.matte)} style={{ position: 'absolute', visibility: 'hidden' }} />
      ) : null}
      <Primitive layer={item} />
      {children}
    </div>
  );
};

const Composite: React.FC<{ plan: Display }> = ({ plan }) => {
  const row = plan.frames[useCurrentFrame()]!;
  const { width } = useVideoConfig();
  const children = (parent: number): React.ReactNode =>
    plan.planes.map((l, i) => {
      const s = row[i];
      return l.parent === parent && s ? (
        <Layer key={i} item={l} state={s}>
          {children(i)}
        </Layer>
      ) : null;
    });
  return (
    <AbsoluteFill
      style={{
        backgroundColor: plan.mode === 'movie' ? 'black' : 'transparent',
        overflow: 'hidden',
      }}
    >
      <div
        style={{
          position: 'absolute',
          inset: 0,
          transformOrigin: '0 0',
          transform: 'scale(' + width / plan.canvas.width + ')',
        }}
      >
        {children(-1)}
      </div>
    </AbsoluteFill>
  );
};

registerRoot(() => (
  <Composition
    id="Canonical"
    component={Composite}
    defaultProps={{ plan: null as unknown as Display }}
    calculateMetadata={({ props: { plan: p } }) => ({
      width: p.resolution.width,
      height: p.resolution.height,
      durationInFrames: p.frames.length,
      fps: Number(p.fps.num) / Number(p.fps.den),
    })}
  />
));

/** Post-schema checks only. Python owns editorial semantics and verifies original files. */
import {createHash} from 'node:crypto';

export const editorialNames = ['timeline','timeline-plan','scene-graph','source-binding','revision-manifest','edit-batch','delivery-projection'] as const;
type Row = Record<string, any>;
const assert = (ok: unknown) => {if (!ok) throw new Error('Invalid editorial relation')};
const unique = (rows: Row[]):Map<string,Row> => {
  const ids=new Map<string,Row>();
  for (const r of rows) {assert(!ids.has(r.id)); ids.set(r.id,r);}
  return ids;
};
const canonical = (x:any):string => Array.isArray(x) ? '['+x.map(canonical).join(',')+']'
  : x && typeof x==='object' ? '{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}'
  : JSON.stringify(x);
const digest = (x:any) => createHash('sha256').update(canonical(x)).digest('hex');
export function checkedFrame(value:bigint):number {
  if (value<0n || value>BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Unsafe backend frame');
  return Number(value);
}
function motion(c:Row,duration:bigint):void {
  const vector=['position','scale','anchor'].includes(c.property);
  assert(c.bounds!=='saturate'||c.property==='opacity');
  let last=-1n;
  c.keys.forEach((k:Row,i:number)=>{
    const f=BigInt(k.frame), mode=k.interpolation??'hold';
    assert(f>last && f<duration);
    last=f;
    for (const value of [k.value,k.velocity,k.redirect?.target]) if(value!=null)assert(Array.isArray(value)===vector);
    if(c.property==='scale')assert(k.value.every((v:number)=>v>0));
    if(c.property==='opacity')assert(k.value>=0 && k.value<=1000);
    if(k.velocity!=null)assert(['hermite','oscillator'].includes(mode)||c.keys[i-1]?.interpolation==='hermite');
    assert((mode==='oscillator')===(k.physics!=null));
    if(k.redirect)assert(k.physics && i+1<c.keys.length && f+BigInt(k.redirect.after)<BigInt(c.keys[i+1].frame));
    if(k.ease){
      const [x,y,z,w]=k.ease;
      assert(['path','cubic'].includes(mode)&&x<=z&&Math.min(y,w)>=-2000&&Math.max(y,w)<=3000);
      if(mode==='path')assert(y>=0 && y<=w && w<=1000);
    } else assert(mode!=='cubic');
    if(mode==='path')assert(c.property==='position');
    else assert(!k.arc&&!k.controls?.length);
    if(i===c.keys.length-1)assert(mode==='hold');
  });
}
function graph(g:Row):void {
  const scenes=unique(g.scenes??[]);
  const nodes=unique([...scenes.values()].flatMap(s=>s.nodes));
  assert(nodes.size<=2048);
  const edges=new Map<string,string[]>();
  for (const s of scenes.values()) {
    const local=unique(s.nodes);
    if(s.camera) {
      const {pan,zoom,layers}=s.camera;
      motion(pan,BigInt(s.duration));motion(zoom,BigInt(s.duration));
      assert(pan.property==='position'&&zoom.property==='scale'&&zoom.keys.every((k:Row)=>[k.value,k.velocity,k.redirect?.target].every(v=>!v||v[0]===v[1])));
      assert(new Map(layers).size===layers.length);
      for(const [id] of layers){const n=local.get(id);assert(n&&!n.parent&&!['mask','effect','camera'].includes(n.kind));}
    }
    let cut=0n;
    for(const time of s.shutter?.cuts??[]){assert(cut<BigInt(time)&&BigInt(time)<BigInt(s.duration));cut=BigInt(time);}
    const order=new Set<string>();
    edges.set('@'+s.id,s.nodes.map((n:Row)=>n.id));
    for (const n of local.values()) {
      if(n.text?.typeset) {
        const t=n.text, style=t.typeset, chain=[t.font_asset,...(style.fallback??[])];
        assert(t.font_asset && new Set(chain).size===chain.length && [...t.content].length<=512);
        const tags=(style.features??[]).map((tag:string)=>tag.replace(/^-/,''));
        assert(new Set(tags).size===tags.length);
        if(style.counter)assert(BigInt(style.counter.frames)<BigInt(n.active.end)-BigInt(n.active.start) && t.align==='end' && t.direction==='ltr');
        let previous=0n;
        for (const m of style.accents??[]) {
          assert(m.start<m.end && m.end<=[...t.content].length && BigInt(m.active.start)>=previous);
          previous=BigInt(m.active.end);
          assert(previous>BigInt(m.active.start)&&previous<=BigInt(n.active.end)-BigInt(n.active.start));
        }
      }
      const key=JSON.stringify([n.parent??null,n.order]);
      assert(!order.has(key));order.add(key);
      const a=BigInt(n.active.start),b=BigInt(n.active.end);
      assert(a<b && b<=BigInt(s.duration));
      if(n.sequence)assert(n.kind==="image" && n.asset);
      if(n.finish){
        const f=n.finish, t=f.transition;
        if(t?.kind==='matte')assert(f.matte_stage!=='before');
        if(t?.reverse)assert(['light','matte','directional'].includes(t.kind));
        assert(!['mask','effect','camera'].includes(n.kind) && !n.effects?.length && (n.masks?.length??0)<=1);
        if(f.matte_stage==='before'||t?.kind==='matte')assert(n.masks?.length===1);
        for(const e of f.stack??[]){
          if(e.to)assert(e.ramp && ['spot','leak','sweep'].includes(e.kind));
          if(e.ramp)assert(e.ramp.start<e.ramp.end && BigInt(e.ramp.end)<b-a);
        }
        if(t)assert(t.timing.start<t.timing.end && BigInt(t.timing.end)<b-a &&
          (t.timing.initial??0)===0 && (t.timing.final??1000)===1000);
      }
      const links:string[]=[];
      function ref(id:string,kind:string) {
        const target=local.get(id);
        assert(target && target.kind===kind && BigInt(target.active.start)<=a && BigInt(target.active.end)>=b);
        links.push(id);
      }
      if(n.parent)ref(n.parent,'group');
      for(const id of n.masks??[])ref(id,'mask');
      for(const id of n.effects??[])ref(id,'effect');
      if(n.kind==='nested'){assert(scenes.has(n.nested)&&b-a<=BigInt(scenes.get(n.nested)!.duration));links.push('@'+n.nested);}
      const required:Record<string,string[]>={group:[],text:['text'],image:['asset'],shape:['shape','fill','size'],mask:['mask'],effect:['blur'],camera:['zoom'],nested:['nested']};
      if(n.kind==='mask' && ['alpha','luminance'].includes(n.mask?.mode))required.mask!.push('asset');
      for (const field of ['text','asset','shape','size','mask','zoom','nested','blur','fill'])
        assert((n[field]!=null)===required[n.kind]!.includes(field));
      assert(!n.transform?.scale || n.transform.scale.every((v:number)=>v>0));
      const props=new Set<string>();
      for (const curve of n.curves??[]) {
        assert(!props.has(curve.property));props.add(curve.property);
        if(curve.version===2){motion(curve,b-a);continue;}
        let last=-1n;
        for (const k of curve.keys){
          const frame=BigInt(k.frame);assert(last<frame&&frame<b-a);last=frame;
          for(const mode of ['spring','bezier','future'])assert((k[mode]!=null)===(k.interpolation===mode));
          if(['position','scale','anchor'].includes(curve.property)){
            assert(Array.isArray(k.value));
            if(curve.property==='scale')assert(k.value.every((v:number)=>v>0));
          } else if(curve.property==='color')assert(typeof k.value==='string'&&(k.interpolation??'hold')==='hold');
          else assert(typeof k.value==='number');
          if(curve.property==='opacity')assert(k.value>=0&&k.value<=1000);
          assert(curve.property!=='gain');
        }
      }
      edges.set(n.id,links);
    }
  }
  const seen=new Map<string,number>();
  function depth(id:string,budget:number):number {
    assert(budget>0);
    if(seen.has(id)){const d=seen.get(id)!;assert(d>0&&d<=budget);return d;}
    seen.set(id,0);
    const d=1+Math.max(0,...edges.get(id)!.map(link=>depth(link,budget-1)));
    seen.set(id,d);return d;
  }
  for(const id of edges.keys()) depth(id,32);
}
function binding(b:Row) {
  assert(b.media_id==='media:'+b.sha256 && (b.kind==='audio')===(b.sample_rate!=null));
  assert(BigInt(b.first.num)>=0n && BigInt(b.first.num)*BigInt(b.limit.den)<BigInt(b.limit.num)*BigInt(b.first.den));
}
function editorial(t:Row,projection:boolean) {
  const tracks=unique(t.tracks??[]),clips=unique(t.clips??[]),sources=unique(t.sources??[]);
  const duration=BigInt(projection?t.frame_range.end:t.settings.duration);
  const fps=projection?t.fps:t.settings.fps;
  const p=BigInt(fps.num),q=BigInt(fps.den);
  assert(p>=q && p<=240n*q && duration*q<=86400n*p);
  assert([...tracks.values()].filter(x=>x.role==='primary').length<=1);
  for(const s of sources.values()){binding(s);if(!projection)assert(s.project_id===t.project_id);}
  graph(t.graph??{});
  const assets=unique(t.assets??[]);
  for(const s of t.graph?.scenes??[])for(const n of s.nodes)if(n.text?.typeset)
    for(const id of [n.text.font_asset,...(n.text.typeset.fallback??[])])assert(assets.get(id)?.kind==='font');
  const scenes=unique(t.graph?.scenes??[]);
  const links=new Map<string,Row[]>();
  const ends=new Map<string,bigint>();
  const items:Row[]=[...clips.values(),...(t.gaps??[])];
  items.sort((a,b)=>BigInt(a.span.start)<BigInt(b.span.start)?-1:1);
  for(const c of items) {
    const tr=tracks.get(c.track);
    const a=BigInt(c.span.start),b=BigInt(c.span.end);
    assert(tr && b>a && b<=duration && (!tr.overlap || tr.role!=='primary'));
    if(!tr!.overlap)assert((ends.get(c.track)??0n)<=a);
    ends.set(c.track,b);
    if(c.kind)continue;
    const audio=['dialogue','voiceover','ambience','music','sfx'].includes(tr!.role);
    assert(audio===!!c.audio && !!c.source!==!!c.scene);
    const n=BigInt(c.source_in?.num??0),d=BigInt(c.source_in?.den??1);
    assert(n>=0n);
    if(c.source){
      const s=sources.get(c.source);
      assert(s && s.kind===(audio?'audio':'video'));
      assert(n*BigInt(s!.first.den)>=d*BigInt(s!.first.num));
      assert((n*p+(b-a)*q*d)*BigInt(s!.limit.den)<=BigInt(s!.limit.num)*p*d);
    } else {
      assert(!audio && scenes.has(c.scene) && n*p%(d*q)===0n && n*p/(d*q)+b-a<=BigInt(scenes.get(c.scene)!.duration));
    }
    if (c.link)links.set(c.link,[...(links.get(c.link)??[]),c]);
  }
  if(!projection)for(const pair of links.values()){
    const [a,b]=pair;
    assert(pair.length===2 && a && b && a.span.start===b.span.start && a.span.end===b.span.end && !!a.audio!==!!b.audio);
    assert(sources.get(a!.source)!.ingestion_id===sources.get(b!.source)!.ingestion_id);
    assert((a!.enabled??true)===(b!.enabled??true));
    assert([tracks.get(a!.track)!.role,tracks.get(b!.track)!.role].sort().join(',')==='dialogue,primary');
    function raw(clip:Row):[bigint,bigint]{
      const origin=sources.get(clip.source)!.origin,start=clip.source_in??{num:'0',den:'1'};
      return [BigInt(origin.num)*BigInt(start.den)+BigInt(start.num)*BigInt(origin.den),BigInt(origin.den)*BigInt(start.den)];
    }
    const [an,ad]=raw(a!),[bn,bd]=raw(b!);
    assert(an*bd===bn*ad);
  }
}
export function relations(name:string,x:Row):void {
  if(name==='scene-graph')graph(x);
  if(name==='timeline-plan'||name==='edit-batch')
    for(const op of x.operations)if(op.op==='graph')graph(op.graph);
  if(name==='source-binding')binding(x);
  if(name==='timeline')editorial(x,false);
  if(name==='delivery-projection'){
    const {projection_hash,...body}=x,p=x.plan;
    assert(digest(body)===projection_hash && digest(p)===x.render_content_hash);
    assert(p.frame_range.start==='0'&&BigInt(p.frame_range.end)>0n);
    assert(p.filename===({voice:'Voice.wav',simple:'Simple-Cuts.mp4',final:'Final-Edit.mp4'} as Row)[p.profile]);
    assert(p.tracks.every((t:Row)=>t.enabled&&t.visible&&!t.mute&&(p.profile==='final'||['dialogue','voiceover'].includes(t.role)||(p.profile==='simple'&&t.role==='primary'))));
    if(p.profile==='voice')assert(!p.resolution&&!p.color&&!p.transitions.length&&!p.graph.scenes.length);
    assert(p.mappings.length===p.clips.length&&p.clips.every((c:Row,i:number)=>c.enabled&&p.mappings[i].clip===c.id));
    editorial(p,true);
  }
}


// Scan already parsed, syntactically valid JSON for duplicate object keys lost by JSON.parse.
export function uniqueKeys(json:string):void {
  const stack:Set<string>[]=[];
  for (const match of json.matchAll(/"(?:[^"\\]|\\.)*"|[{}]/g)){
    const token=match[0];
    if(token==='{') stack.push(new Set<string>());
    else if(token==='}')stack.pop();
    else {
      let pos=match.index+token.length;
      while(pos<json.length&&/\s/.test(json[pos]!))pos++;
      if(json[pos]!==':')continue;
      const scope=stack.at(-1)!,key=JSON.parse(token);
      assert(!scope.has(key));scope.add(key);
    }
  }
}

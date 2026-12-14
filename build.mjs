import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
const require = createRequire(import.meta.url);
const tf=require('@tensorflow/tfjs');
const coco=require('@tensorflow-models/coco-ssd');
const jpeg=require('jpeg-js');
const root = new URL('./', import.meta.url);
process.chdir(fileURLToPath(root));
const base = 'https://storage.googleapis.com/tfjs-models/savedmodel/ssdlite_mobilenet_v2/';
async function get(url) {
  let error;
  for (let i=0;i<3;i++) {
    try {
      const res=await fetch(url,{signal:AbortSignal.timeout(90000)});
      if(!res.ok) throw Error(`${res.status} ${res.statusText}`);
      const bytes=Buffer.from(await res.arrayBuffer());
      if(!bytes.length) throw Error('Empty asset');
      return bytes;
    } catch(e) {error=e;console.warn('Download attempt',i+1,url,e.message);}
  }
  throw Error(`Could not acquire trained model asset ${url}: ${error.message}`);
}
const sha=b=>createHash('sha256').update(b).digest('hex');
const source=await fs.readFile('index.html','utf8');
await fs.rm('dist',{recursive:true,force:true});
await fs.rm('offline',{recursive:true,force:true});
await fs.mkdir('dist/ai/model',{recursive:true});
const manifestBytes=await get(base+'model.json');
const manifest=JSON.parse(manifestBytes);
if(!manifest.modelTopology||!manifest.weightsManifest?.length) throw Error('Invalid trained model manifest');
const files=new Map();
for(const g of manifest.weightsManifest) for(const name of g.paths) {
  if(!/^[a-zA-Z0-9_.-]+$/.test(name)) throw Error('Unexpected shard path '+name);
  if(!files.has(name)) files.set(name,await get(new URL(name,base)));
}
const ordered=manifest.weightsManifest.flatMap(g=>g.paths.map(n=>files.get(n)));
const weights=Buffer.concat(ordered);
const specs=manifest.weightsManifest.flatMap(g=>g.weights);
const artifacts={...manifest,weightSpecs:specs,weightData:weights.buffer.slice(weights.byteOffset,weights.byteOffset+weights.byteLength)};
delete artifacts.weightsManifest;
// Both the offline edition and this real-inference gate use a custom model loader.
const route='design-ease-embedded://coco-ssd';
tf.io.registerLoadRouter(url=>url===route?{load:async()=>artifacts}:null);
await tf.setBackend('cpu');await tf.ready();
console.log('Running live pretrained-model inference on room photographs (CPU)…');
const detector=await coco.load({base:'lite_mobilenet_v2',modelUrl:route});
const report={model:'COCO-SSD lite_mobilenet_v2',tfVersion:tf.version.tfjs,buildTime:new Date().toISOString(),modelSha256:sha(manifestBytes),weightsSha256:sha(weights),tests:[]};
for(const name of ['de-bedroom.jpg','de-living.jpg']) {
  const im=jpeg.decode(await fs.readFile(name),{useTArray:true});
  const rgb=new Uint8Array(im.width*im.height*3);
  for(let i=0,j=0;i<im.data.length;i+=4){rgb[j++]=im.data[i];rgb[j++]=im.data[i+1];rgb[j++]=im.data[i+2];}
  const t=tf.tensor3d(rgb,[im.height,im.width,3],'int32');
  try {
    const predictions=await detector.detect(t,35,.35);
    if(!Array.isArray(predictions)||predictions.some(p=>!Number.isFinite(p.score)||!Array.isArray(p.bbox)||p.bbox.length!==4||!p.bbox.every(Number.isFinite)))throw Error('Malformed model predictions');
    report.tests.push({fixture:name,predictions});
    console.log(name,JSON.stringify(predictions));
  } finally {t.dispose();}
}
detector.dispose();
if(!report.tests.some(t=>t.predictions.some(p=>['bed','chair','couch','dining table'].includes(p.class)&&p.score>=.35))) throw Error('No recognizable furniture found in either sample; inspect the actual model results before publishing.');
report.passed=true;
const tfDir=path.dirname(require.resolve('@tensorflow/tfjs/package.json'));
const cocoDir=path.dirname(require.resolve('@tensorflow-models/coco-ssd/package.json'));
const tfJS=await fs.readFile(path.join(tfDir,'dist/tf.min.js'),'utf8');
const cocoJS=await fs.readFile(path.join(cocoDir,'dist/coco-ssd.min.js'),'utf8');
await fs.writeFile('dist/ai/tf.min.js',tfJS);
await fs.writeFile('dist/ai/coco-ssd.min.js',cocoJS);
await fs.writeFile('dist/ai/model/model.json',manifestBytes);
for(const [name,bytes] of files) await fs.writeFile('dist/ai/model/'+name,bytes);
await fs.writeFile('dist/index.html',source);
await fs.writeFile('dist/ai/inference-test.json',JSON.stringify(report,null,2));
// Advanced semantic segmentation is optional if its independent upstream model is unavailable.
// Publish only a VERIFIED segmenter, never a fake mask or fixture in the customer workflow.
let segReport={model:'DeepLab v3 ADE20K (1-byte quantized)',passed:false,tests:[]};
try {
  const deeplab=require('@tensorflow-models/deeplab');
  const urls=[deeplab.getURL('ade20k',1),'https://www.kaggle.com/models/tensorflow/deeplab/tfjs/ade20k/1/model.json?tfjs-format=file'].filter(Boolean);
  let sg,sgBytes,srcUrl,lastError;
  async function fetchSeg(url){const res=await fetch(url,{signal:AbortSignal.timeout(30000)});if(!res.ok)throw Error('HTTP '+res.status);return {bytes:Buffer.from(await res.arrayBuffer()),url:res.url};}
  for(const u of [...new Set(urls)]){try{let x=await fetchSeg(u);let m=JSON.parse(x.bytes);if(!m.modelTopology||!m.weightsManifest?.length)throw Error('Invalid semantic model manifest');sg=m;sgBytes=x.bytes;srcUrl=u;break}catch(e){lastError=e;console.warn('Segmentation source failed:',u,e.message)}}
  if(!sg)throw Error('No segmentation manifest: '+lastError?.message);
  const sgFiles=new Map();
  for(const g of sg.weightsManifest)for(const n of g.paths){if(!/^[a-zA-Z0-9_.-]+$/.test(n))throw Error('Unsafe segmentation shard');if(sgFiles.has(n))continue;let u=new URL(n,srcUrl);u.search=new URL(srcUrl).search;try{sgFiles.set(n,(await fetchSeg(u)).bytes)}catch(e){u.search='';sgFiles.set(n,(await fetchSeg(u)).bytes)}}
  const sgWeights=Buffer.concat(sg.weightsManifest.flatMap(g=>g.paths.map(n=>sgFiles.get(n))));
  const sgArt={...sg,weightSpecs:sg.weightsManifest.flatMap(g=>g.weights),weightData:sgWeights.buffer.slice(sgWeights.byteOffset,sgWeights.byteOffset+sgWeights.byteLength)};delete sgArt.weightsManifest;
  const sgRoute='design-ease-embedded://ade20k';tf.io.registerLoadRouter(u=>u===sgRoute?{load:async()=>sgArt}:null);
  const seg=await deeplab.load({base:'ade20k',quantizationBytes:1,modelUrl:sgRoute});
  try{
    const im=jpeg.decode(await fs.readFile('de-bedroom.jpg'),{useTArray:true});const rgb=new Uint8Array(im.width*im.height*3);for(let i=0,j=0;i<im.data.length;i+=4){rgb[j++]=im.data[i];rgb[j++]=im.data[i+1];rgb[j++]=im.data[i+2];}
    const t=tf.tensor3d(rgb,[im.height,im.width,3],'int32');
    try{const r=await seg.segment(t);if(!r.width||!r.height||r.segmentationMap?.length!==r.width*r.height*4||!Object.keys(r.legend||{}).some(k=>/wall|floor|ceiling/i.test(k)))throw Error('No room-surface classes in model output');segReport.tests.push({fixture:'de-bedroom.jpg',classes:Object.keys(r.legend),width:r.width,height:r.height});console.log('Verified semantic classes:',Object.keys(r.legend));}finally{t.dispose()}
  }finally{seg.dispose?.()}
  const sgDir=path.dirname(require.resolve('@tensorflow-models/deeplab/package.json'));
  const sgJS=await fs.readFile(path.join(sgDir,'dist/deeplab.min.js'));
  await fs.mkdir('dist/ai/segmentation',{recursive:true});
  await fs.writeFile('dist/ai/deeplab.min.js',sgJS);await fs.writeFile('dist/ai/segmentation/model.json',sgBytes);
  for(const [n,b] of sgFiles)await fs.writeFile('dist/ai/segmentation/'+n,b);
  try{await fs.copyFile(path.join(sgDir,'LICENSE'),'dist/ai/deeplab-LICENSE.txt')}catch(e){if(e.code!=='ENOENT')throw e}
  segReport={...segReport,passed:true,manifestSha256:sha(sgBytes),weightsSha256:sha(sgWeights)};
}catch(e){segReport.error=String(e.message||e);console.warn('Advanced segmentation unavailable. Core COCO-SSD and guided design remain active:',segReport.error);}
await fs.writeFile('dist/ai/segmentation-test.json',JSON.stringify(segReport,null,2));

for(const [dir,name] of [[tfDir,'tensorflow-js'],[cocoDir,'coco-ssd']]){try{await fs.copyFile(path.join(dir,'LICENSE'),'dist/ai/'+name+'-LICENSE.txt')}catch(e){if(e.code!=='ENOENT')throw e;}}
// Produce a separate genuinely self-contained file for offline testing. No photo or model network requests.
const meta={...manifest,weightSpecs:specs};delete meta.weightsManifest;
const packedCode=`globalThis.DE_EMBEDDED_MODEL=true;\nconst deEmbeddedMeta=${JSON.stringify(meta)};\nconst deEmbeddedChunks=${JSON.stringify(ordered.map(b=>b.toString('base64')))};\ntf.io.registerLoadRouter(url=>url==='${route}'?{load:async()=>{const size=deEmbeddedChunks.reduce((n,b)=>n+Math.floor(b.length*3/4)-(b.endsWith('==')?2:b.endsWith('=')?1:0),0);const bytes=new Uint8Array(size);let off=0;for(const chunk of deEmbeddedChunks){const raw=atob(chunk);for(let i=0;i<raw.length;i++)bytes[off++]=raw.charCodeAt(i);}return {...deEmbeddedMeta,weightData:bytes.buffer};}}:null);`;
const script=s=>'<script>'+s.replace(/<\/script/gi,'<\\/script')+'\n</script>';
const embedded=source.replace('</head>',()=>script(tfJS)+script(cocoJS)+script(packedCode)+'</head>');
await fs.mkdir('offline',{recursive:true});
await fs.writeFile('offline/Design-Ease-Offline.html',embedded);
await fs.writeFile('offline/inference-test.json',JSON.stringify(report,null,2));
console.log('PASS: genuine model predictions recorded. Hosted site: dist/. Offline HTML: offline/Design-Ease-Offline.html.');

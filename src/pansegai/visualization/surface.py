"""Offline surface views of an existing mask; never changes a prediction."""
from pathlib import Path
import base64
import hashlib
import html
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np


def render_surface(mask_path: Path, output_dir: Path, *, title='PanSegAI predicted surface'):
    """Export full-resolution marching-cubes vertices in affine world coordinates."""
    from skimage.measure import marching_cubes
    mask_path = Path(mask_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError('3D output directory already exists; choose a new directory.')
    image = nib.load(mask_path)
    data = np.asarray(image.dataobj)
    affine = np.asarray(image.affine, dtype=float)
    if (data.ndim != 3 or not np.isfinite(data).all() or not np.isin(data, [0, 1, 2]).all()
            or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3,:3])) < 1e-12):
        raise ValueError('3D rendering requires a finite 3D label mask and a valid affine.')
    unit = image.header.get_xyzt_units()[0]
    scale = {'mm':1., 'meter':1000., 'micron':.001}.get(unit, 1.)
    unit_label = 'mm' if unit in {'mm','meter','micron'} else 'world units (header unspecified)'
    foreground = data > 0
    vertices = np.empty((0,3)); faces = np.empty((0,3),dtype=int)
    if foreground.any():
        # Padding closes surfaces at the image edge. Removing the one-voxel
        # padding before the full affine preserves half-voxel boundary positions.
        vertices, faces, _, _ = marching_cubes(np.pad(foreground,1), .5, allow_degenerate=False)
        vertices = nib.affines.apply_affine(affine, vertices - 1) * scale
    output_dir.mkdir(parents=True)
    with mask_path.open('rb') as stream:
        source_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = {'schema_version':1,'source_mask_sha256':source_sha,'source_mask':mask_path.name,
                'coordinate_system':'NIfTI affine world RAS','units':unit_label,
                'method':'Full-resolution marching cubes at0.5; no smoothing, cleanup or decimation',
                'source_mask_modified':False,'foreground_voxels':int(foreground.sum()),
                'vertex_count':len(vertices),'triangle_count':len(faces),'empty_prediction':not foreground.any()}
    mesh = {'vertices':vertices.round(6).tolist(),'faces':faces.tolist(),'provenance':manifest}
    (output_dir/'surface.json').write_text(json.dumps(mesh,separators=(',',':'))+'\n')
    with (output_dir/'surface.obj').open('w') as stream:
        stream.write('# PanSegAI predicted foreground; RAS '+unit_label+'\n')
        for vertex in vertices:stream.write('v '+' '.join(f'{x:.6f}' for x in vertex)+'\n')
        for face in faces:stream.write('f '+' '.join(str(int(x)+1) for x in face)+'\n')
    figure=plt.figure(figsize=(8,7),facecolor='#101720');axis=figure.add_subplot(projection='3d')
    axis.set_facecolor('#101720');axis.tick_params(colors='#cad5e1');axis.grid(False)
    if len(faces):
        triangles=vertices[faces];normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        light=.35+.65*np.abs(normal@np.array([.3,.4,.866]))
        colours=np.column_stack([light*.54,light*.45,light*.98,np.ones(len(faces))])
        axis.add_collection3d(Poly3DCollection(triangles,facecolors=colours,edgecolors='none'))
        lo=vertices.min(0);hi=vertices.max(0);centre=(lo+hi)/2;radius=max((hi-lo).max()/2,1)
        axis.set_xlim(centre[0]-radius,centre[0]+radius);axis.set_ylim(centre[1]-radius,centre[1]+radius);axis.set_zlim(centre[2]-radius,centre[2]+radius)
        axis.set_box_aspect((1,1,1));axis.view_init(elev=25,azim=-60)
    else:axis.text2D(.2,.5,'Empty prediction: no surface to display',transform=axis.transAxes,color='white')
    for setter,label in [(axis.set_xlabel,'R / L'),(axis.set_ylabel,'A / P'),(axis.set_zlabel,'S / I')]:setter(label+' ('+unit_label+')',color='#cad5e1')
    axis.set_title(title,color='white',pad=20);figure.tight_layout();figure.savefig(output_dir/'surface.png',dpi=160,facecolor=figure.get_facecolor());plt.close(figure)
    fallback=base64.b64encode((output_dir/'surface.png').read_bytes()).decode()
    page=_PAGE.replace('__TITLE__',html.escape(title)).replace('__MESH__',json.dumps(mesh,separators=(',',':'))).replace('__PNG__',fallback)
    (output_dir/'index.html').write_text(page)
    (output_dir/'surface_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


_PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>body{margin:0;background:#101720;color:#e5edf6;font:16px system-ui}main{max-width:1100px;margin:auto;padding:24px}h1{font-size:25px;margin-bottom:8px}p{color:#bac8d8}canvas{width:100%;height:65vh;min-height:350px;background:#131e2c;border-radius:14px;touch-action:none}button{padding:10px 18px;border:1px solid #7f70ca;border-radius:8px;background:#292247;color:white;cursor:pointer}img{max-width:100%}small{display:block;color:#bac8d8;margin-top:16px}</style>
<main><h1>__TITLE__</h1><p>Drag to rotate. Scroll to zoom. Surface of the saved prediction in physical RAS coordinates.</p><button id="reset">Reset view</button> <span id="status" role="status"></span><p id="coordinates"></p><canvas id="surface" aria-label="Interactive 3D predicted surface"></canvas><img id="fallback" hidden alt="Static three-dimensional view of the prediction" src="data:image/png;base64,__PNG__"><small>Display only. The source mask is unchanged. No smoothing or component removal. Research use only.</small></main>
<script type="application/json" id="mesh">__MESH__</script><script>
'use strict';const mesh=JSON.parse(document.querySelector('#mesh').textContent),canvas=document.querySelector('canvas'),status=document.querySelector('#status');
document.querySelector('#coordinates').textContent='R: right · A: anterior · S: superior. Units: '+mesh.provenance.units+'.';
const gl=canvas.getContext('webgl',{antialias:true,preserveDrawingBuffer:true});
if(!mesh.faces.length){canvas.hidden=true;status.textContent='Empty prediction: no surface to display.';document.querySelector('#reset').disabled=true;}
else if(!gl){canvas.hidden=true;document.querySelector('#fallback').hidden=false;status.textContent='WebGL unavailable. Showing the saved static surface.';}
else{
const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];for(const v of mesh.vertices)for(let a=0;a<3;a++){low[a]=Math.min(low[a],v[a]);high[a]=Math.max(high[a],v[a]);}const centre=low.map((x,i)=>(x+high[i])/2);
let radius=1;for(const v of mesh.vertices)radius=Math.max(radius,Math.hypot(...v.map((x,i)=>x-centre[i])));
const points=[],normals=[];for(const f of mesh.faces){const t=f.map(i=>mesh.vertices[i].map((x,j)=>(x-centre[j])/radius)),a=t[1].map((x,i)=>x-t[0][i]),b=t[2].map((x,i)=>x-t[0][i]),n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],length=Math.hypot(...n)||1;for(const v of t){points.push(...v);normals.push(...n.map(x=>x/length));}}
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error('3D shader could not be compiled');return s;}
const program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,'attribute vec3 p;attribute vec3 n;uniform mat3 rotation;uniform float aspect;uniform float zoom;varying vec3 normal;void main(){vec3 q=rotation*p;normal=rotation*n;gl_Position=vec4(q.x*zoom/aspect,q.y*zoom,-q.z*.4,1.0);}'));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,'precision mediump float;varying vec3 normal;void main(){float light=.32+.68*abs(dot(normalize(normal),normalize(vec3(.3,.5,1.))));gl_FragColor=vec4(vec3(.62,.51,.98)*light,1.);}'));gl.linkProgram(program);gl.useProgram(program);
for(const [name,data] of [['p',points],['n',normals]]){const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STATIC_DRAW);const attribute=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(attribute);gl.vertexAttribPointer(attribute,3,gl.FLOAT,false,0,0);}
let yaw=-.6,pitch=.4,zoom=.85,drag=null;function draw(){const ratio=window.devicePixelRatio||1;canvas.width=canvas.clientWidth*ratio;canvas.height=canvas.clientHeight*ratio;gl.viewport(0,0,canvas.width,canvas.height);gl.enable(gl.DEPTH_TEST);gl.clearColor(.075,.118,.173,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);const c=Math.cos(yaw),s=Math.sin(yaw),a=Math.cos(pitch),b=Math.sin(pitch);gl.uniformMatrix3fv(gl.getUniformLocation(program,'rotation'),false,new Float32Array([c,b*s,-a*s,0,a,b,s,-b*c,a*c]));gl.uniform1f(gl.getUniformLocation(program,'aspect'),canvas.width/canvas.height);gl.uniform1f(gl.getUniformLocation(program,'zoom'),zoom);gl.drawArrays(gl.TRIANGLES,0,points.length/3);}
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};canvas.onpointerup=canvas.onpointercancel=()=>drag=null;canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];draw();};canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.2,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw();};document.querySelector('#reset').onclick=()=>{yaw=-.6;pitch=.4;zoom=.85;draw();};window.addEventListener('resize',draw);status.textContent=mesh.faces.length.toLocaleString()+' triangles · exact affine coordinates';draw();}
</script></html>'''

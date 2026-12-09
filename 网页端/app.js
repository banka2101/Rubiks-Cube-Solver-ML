const $=id=>document.getElementById(id), faces='URFDLB', order=[2,1,5,4,0,3], names='上右前下左后'
const colors=['#f7faff','#ff5258','#25c78b','#ffdb42','#ff902e','#4184ff']
const X=[1,0,0],Y=[0,1,0],Z=[0,0,1], mul=(v,k)=>v.map(x=>x*k), neg=v=>mul(v,-1)
const normal=[Y,X,Z,neg(Y),neg(X),neg(Z)], right=[X,neg(Z),X,X,Z,neg(X)], up=[neg(Z),Y,Y,Z,Y,Y]
const add=(a,b)=>a.map((x,i)=>x+b[i]), dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0)
const cross=([a,b,c],[d,e,f])=>[b*f-c*e,c*d-a*f,a*e-b*d]
function rotate(v,a,t){
  return add(add(mul(v,Math.cos(t)),mul(cross(a,v),Math.sin(t))),mul(a,dot(a,v)*(1-Math.cos(t))))
}
let n=2, slots=[], photos=[], index=0, busy=false, guideId=0
function geometry(){
  slots=[]
  for(let f=0;f<6;f++)for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    let p=add(mul(normal[f],n-1),add(mul(right[f],2*c-n+1),mul(up[f],n-1-2*r)))
    slots.push({p,v:normal[f],a:right[f],b:up[f],f})
  }
}
const axis=m=>normal[faces.indexOf(m[0])]
const angle=m=>Math.PI/2*(m.endsWith("'")?1:m.endsWith('2')?-2:-1)
function turn(state,m){
  const out=state.slice(),ax=axis(m)
  slots.forEach(({p,v},i)=>{
    if(dot(p,ax)!==n-1)return
    const q=rotate(p,ax,angle(m)).map(Math.round),w=rotate(v,ax,angle(m)).map(Math.round)
    const j=slots.findIndex(s=>String(s.p)===String(q)&&String(s.v)===String(w))
    if(j<0)throw Error('动画坐标异常')
    out[j]=state[i]
  })
  return out
}
// Project sticker corners after rotating the moving layer in world coordinates.
function draw(ctx,state,x,y,size,rx,ry,m,t,guide=false){
  const camera=v=>rotate(rotate(v,Y,ry),X,rx)
  const polys=[]
  slots.forEach(({p,v,a,b,f},i)=>{
    const moving=m&&dot(p,axis(m))===n-1
    const project=q=>camera(moving?rotate(q,axis(m),angle(m)*t):q)
    if(project(v)[2]<.001)return
    const center=add(p,v)
    const points=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,w])=>project(add(center,add(mul(a,u*.97),mul(b,w*.97)))))
    polys.push({points,z:project(center)[2],color:colors[state[i]],moving,f,i})
  })
  const k=size/(2*n)
  for(const {points,color,moving,f,i} of polys.sort((a,b)=>a.z-b.z)){
    ctx.beginPath()
    points.forEach(([u,v])=>ctx.lineTo(x+k*u,y-k*v))
    ctx.closePath()
    ctx.lineJoin='round'
    ctx.fillStyle=color
    ctx.fill()
    ctx.lineWidth=k*.09
    ctx.strokeStyle=moving?'#80fff1':'#0a1627'
    ctx.stroke()
  }
  if(guide)for(let f=0;f<6;f++){
    if(camera(normal[f])[2]>.24){
      ctx.fillStyle='#132b48';ctx.font='bold 26px sans-serif';ctx.textAlign='center'
      const center=camera(normal[f])
      ctx.fillText(names[f],x+k*n*center[0],y-k*n*center[1]+9)
    }
  }
}
const ease=t=>.5-.5*Math.cos(Math.PI*t)
function guide(){
  cancelAnimationFrame(guideId)
  const f=order[index], ctx=$('guide').getContext('2d'),start=performance.now()
  $('which').textContent=(index+1)+' / 6　'+names[f]+'面'
  $('hint').textContent=['任选一面作为前面，记住顶边。示意颜色仅用于区分方向。','从初始姿势把右面转向镜头，顶边保持在上。','从初始姿势水平转半圈，顶边保持在上。','从初始姿势把左面转向镜头，顶边保持在上。','回到前面朝向镜头的姿势，把顶面翻向镜头，后面在画面上方。','回到前面朝向镜头的姿势，把底面翻向镜头，前面在画面上方。'][index]
  function frame(now){
    const t=ease(Math.min(1,Math.max(0,(now-start-500)/1650)))
    ctx.clearRect(0,0,760,540)
    draw(ctx,slots.map(s=>s.f),380,270,299,.42*(1-t)+[1,0,0,-1,0,0][f]*t*Math.PI/2,-.5*(1-t)+[0,-1,0,0,1,-2][f]*t*Math.PI/2,null,0,true)
    if(t<1)guideId=requestAnimationFrame(frame)
  }
  guideId=requestAnimationFrame(frame)
}
function say(s){
  if(!$('voice').checked||!window.speechSynthesis)return
  speechSynthesis.cancel()
  const u=new SpeechSynthesisUtterance(s)
  u.lang='zh-CN'
  speechSynthesis.speak(u)
}
function select(i){
  index=(i+6)%6
  guide();render();say($('hint').textContent)
}
function reset(size){
  if(busy)return
  if(photos.some(Boolean)&&!confirm('清空本次照片并重新开始？'))return
  n=size;photos=[];geometry();$('msg').textContent=''
  $('two').className=n===2?'on':''
  $('three').className=n===3?'on':''
  select(0)
}
function button(label,action){
  const el=document.createElement('button')
  el.textContent=label;el.onclick=action
  return el
}
function render(){
  const count=photos.filter(Boolean).length
  $('count').textContent='已识别 '+count+' / 6'
  $('solve').disabled=busy||count!==6
  for(const id of ['two','three','clear','batch','folder','demo'])$(id).disabled=busy
  $('faces').replaceChildren()
  order.forEach((f,i)=>{
    const el=document.createElement('div'),p=photos[f]
    el.className='slot'+(index===i?' active':'')
    el.append(button((i+1)+' · '+names[f]+'面',()=>select(i)))
    const upload=()=>{if(!busy){select(i);$('single').click()}}
    if(!p)el.append(button('+',upload)),el.lastChild.className='add'
    else{
      const box=document.createElement('div'),img=new Image(),grid=document.createElement('div')
      img.src='data:image/jpeg;base64,'+p.preview
      img.style.transform='rotate('+p.rotation*90+'deg)'
      grid.className='grid';grid.style.gridTemplateColumns='repeat('+n+',1fr)'
      p.colors.forEach((c,j)=>{
        const tile=button('',()=>{
          if(busy)return
          $('swatches').replaceChildren(...colors.map((col,k)=>{
            const b=button('',()=>{p.colors[j]=k;$('picker').close();$('msg').textContent='';render()})
            b.style.background=col;b.title='白红绿黄橙蓝'[k];return b
          }))
          $('picker').showModal()
        })
        tile.style.background=colors[c];tile.title='白红绿黄橙蓝'[c];grid.append(tile)
      })
      box.append(img,grid);el.append(box,button('重传',upload),button('↻',()=>{
        if(busy)return
        p.rotation++;p.colors=p.colors.map((_,j)=>p.colors[(n-1-j%n)*n+Math.floor(j/n)])
        $('msg').textContent='';render()
      }))
    }
    $('faces').append(el)
  })
}
async function post(path,body){
  const r=await fetch(path,{method:'POST',headers:{'X-Cube':'local'},body})
  const obj=await r.json()
  if(!r.ok)throw Error(obj.error)
  return obj
}
async function upload(files,single){
  if(busy||!files.length)return
  const list=[...files].filter(f=>/\.(jpe?g|webp|bmp|png)$/i.test(f.name))
  if(list.length!==(single?1:6))return $('msg').textContent='请选择'+(single?'一':'六')+'张 JPG、PNG、WebP 或 BMP 照片。'
  list.sort((a,b)=>a.name.localeCompare(b.name,'zh',{numeric:true}))
  const keys=list.map(file=>{
    const key=file.name.split('.')[0].toUpperCase()
    return key.length===1?'FRBLUD前右后左上下123456'.indexOf(key)%6:-1
  })
  if(!single&&new Set(keys).size===6&&!keys.includes(-1)){
    const sorted=order.map((_,i)=>list[keys.indexOf(i)])
    list.splice(0,6,...sorted)
  }
  const first=index,errors=[]
  busy=true
  if(!single)photos=[]
  try{
    for(const [i,file] of list.entries()){
      const j=single?first:i,f=order[j]
      index=j;guide();render()
      $('msg').textContent='正在识别'+names[f]+'面 · '+file.name
      try{photos[f]={...await post('/scan/'+n,file),rotation:0}}
      catch(e){errors.push(names[f]+'面 '+file.name+' · '+e.message)}
    }
    $('msg').textContent=errors.join('\n')||'请对照照片检查色块和方向。'
    if(single&&!errors.length&&first<5)select(first+1)
  }finally{busy=false;render()}
}
for(const [id,input] of [['batch','multi'],['folder','dir']])$(id).onclick=()=>$(input).click()
for(const id of ['multi','dir','single'])$(id).onchange=e=>{upload(e.target.files,id==='single');e.target.value=''}
$('prev').onclick=()=>select(index-1);$('next').onclick=()=>select(index+1);$('again').onclick=guide
$('two').onclick=()=>reset(2);$('three').onclick=()=>reset(3);$('clear').onclick=()=>reset(n)

let worker,states=[],moves=[],step=0,animating=false,auto=false,example=false,timer
function solve3(data){
  worker??=new Worker('worker.js')
  return new Promise((resolve,reject)=>{
    worker.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data)
    worker.onerror=()=>{worker.terminate();worker=null;reject(Error('三阶求解器加载失败'))}
    worker.postMessage(data)
  })
}
async function start(demo){
  if(busy)return
  busy=true;render()
  try{
    let s=demo?slots.map(p=>p.f):photos.flatMap(p=>p.colors)
    if(demo)for(const m of ["R","U","F'","L2","D","B'"])s=turn(s,m)
    const bad=colors.map((_,i)=>s.filter(x=>x===i).length).map((v,i)=>v===n*n?'':'白红绿黄橙蓝'[i]+v+'格').filter(Boolean)
    if(bad.length)throw Error('每色应有 '+n*n+' 格，请检查 '+bad.join('、'))
    $('msg').textContent='正在本机求解并校验每一步…'
    const result=n===2?await post('/solve/2',JSON.stringify(s)):await solve3(s)
    moves=result.moves;states=[s]
    for(const m of moves){s=turn(s,m);states.push(s)}
    if(s.some((c,i)=>c!==s[i-i%(n*n)]))throw Error('动画回放验证未通过')
    example=demo;step=0;$('msg').textContent=''
    $('capture').hidden=true;$('player').hidden=false
    window.scrollTo(0,0);paint();say(moves.length?'请保持前面朝向自己，点击下一步':'魔方已经还原')
  }catch(e){$('msg').textContent=e.message}
  finally{busy=false;render()}
}
function paint(i=step,t=0){
  const ctx=$('view').getContext('2d')
  ctx.clearRect(0,0,1400,760)
  draw(ctx,states[i],495,380,430,.46,-.58,moves[i],t)
  draw(ctx,states[i],1130,380,235,-.46,Math.PI-.58,moves[i],t)
  ctx.fillStyle='#a7bddb';ctx.textAlign='center';ctx.font='26px sans-serif'
  ctx.fillText('背面视角',1130,625)
  $('step').textContent=(example?'示例 · ':'')+(step===moves.length?'已还原 ✓':'第 '+(step+1)+' / '+moves.length+' 步')
  $('progress').max=moves.length||1;$('progress').value=moves.length?step:1
  $('play').textContent=auto?'暂停':'连续播放'
  $('undo').disabled=animating||auto||!step
  $('repeat').disabled=animating||auto||!moves.length
  $('back').disabled=animating
  $('advance').disabled=animating||auto||step===moves.length
  $('play').disabled=step===moves.length
}
function pause(){auto=false;clearTimeout(timer)}
function animate(replay=false){
  if(animating)return
  const i=replay?Math.max(0,step-1):step
  if(!moves[i])return
  animating=true
  const start=performance.now(),duration=moves[i].endsWith('2')?2300:1500
  say('第'+(i+1)+'步')
  function frame(now){
    const t=Math.min(1,Math.max(0,(now-start-300)/duration))
    paint(i,ease(t))
    if(t<1)return requestAnimationFrame(frame)
    animating=false;step=i+1
    if(step===moves.length){pause();say('还原完成')}
    paint()
    if(auto)timer=setTimeout(()=>animate(),1300)
  }
  requestAnimationFrame(frame)
}
$('solve').onclick=()=>start(false);$('demo').onclick=()=>start(true)
$('advance').onclick=()=>animate();$('repeat').onclick=()=>animate(true)
$('undo').onclick=()=>{step--;paint()}
$('play').onclick=()=>{if(auto)pause();else{auto=true;animate()}if(!animating)paint()}
$('back').onclick=()=>{pause();$('player').hidden=true;$('capture').hidden=false;guide()}
reset(2)
fetch('/health').then(r=>r.json()).then(o=>$('device').textContent='● 本机在线 · '+(o.device.startsWith('cuda')?'GPU':'CPU')).catch(()=>$('device').textContent='本机服务离线')

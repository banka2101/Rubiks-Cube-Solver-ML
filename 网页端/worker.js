importScripts('package/lib/cube.js','package/lib/solve.js')
function parity(a){
  return a.reduce((v,x,i)=>v+a.slice(i+1).filter(y=>x>y).length,0)%2
}
onmessage=({data})=>{
  try{
    const centers=data.filter((_,i)=>i%9===4)
    if(new Set(centers).size!==6) throw Error('六个中心颜色应各不相同')
    const s=data.map(x=>'URFDLB'[centers.indexOf(x)]).join('')
    const c=Cube.fromString(s)
    if(c.asString()!==s || new Set(c.cp).size!==8 || new Set(c.ep).size!==12 ||
       c.co.reduce((a,b)=>a+b)%3 || c.eo.reduce((a,b)=>a+b)%2 || parity(c.cp)!==parity(c.ep))
      throw Error('无法拼成合法魔方，请核对六面位置、方向和颜色')
    if(c.isSolved()) return postMessage({moves:[]})
    Cube.initSolver()
    const moves=c.solve().trim().split(/ +/)
    if(!c.move(moves.join(' ')).isSolved()) throw Error('解法验证失败')
    postMessage({moves})
  }catch(e){postMessage({error:e.message})}
}

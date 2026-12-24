// Single-scatter light in uniform snowy air around a straight bridge. Cross-section x,y; bridge runs along z.
import fs from 'fs';
const V={
 A_rail_wide:   {x:3.9,y:-0.2,tilt:0, w:60},   // strip outside the parapet foot, broad spread
 B_rail_tight:  {x:3.45,y:-0.2,tilt:0, w:60},  // same, almost touching the wall
 C_rail_outward:{x:3.9,y:-0.2,tilt:25,w:22},   // strip aimed up and outward, narrower beam
 D_low_flood:   {x:7.0,y:-6, tilt:0, w:30},    // floods low on the piers aimed up
 E_low_outward: {x:7.0,y:-6, tilt:20,w:22},
};
const name=process.argv[2], L=V[name], W=234,H=134, half=3.3, par=1.0, eye=1.6, sig=0.03, g=0.5;
const f=(W/2)/Math.tan(33*Math.PI/180), hy=94; // horizon row as in the reference (470/669)
const out=new Float32Array(W*H), lamps=[]; for(let z=-20;z<150;z+=2.5) lamps.push(z);
const hg=c=>(1-g*g)/(4*Math.PI*Math.pow(1+g*g-2*g*c,1.5));
for(let j=0;j<hy;j++)for(let i=0;i<W;i++){
 let dx=(i+.5-W/2)/f, dy=(hy-j)/f, dz=1; const n=Math.hypot(dx,dy,dz); dx/=n;dy/=n;dz/=n;
 let sum=0; const N=44,T=150;
 for(let k=0;k<N;k++){ const u=(k+.5)/N, t=T*u*u, dt=2*T*u/N, X=dx*t,Y=eye+dy*t,Z=dz*t; if(Math.abs(X)>half&&Y<-6)break;
  let e=0;
  for(const s of[-1,1]){ const lx=s*L.x, ly=L.y; let blocked=false;
   for(const wx of[-half,half]){ const a=(wx-lx)/(X-lx); if(a>0&&a<1&&ly+a*(Y-ly)<par) blocked=true; }
   if(blocked)continue;
   const ang=Math.atan2((X-lx)*s,Y-ly)*180/Math.PI-L.tilt, em=Math.exp(-0.5*(ang/L.w)**2); if(em<1e-3)continue;
   for(const lz of lamps){ const ax=X-lx,ay=Y-ly,az=Z-lz,d2=ax*ax+ay*ay+az*az+.05,d=Math.sqrt(d2);
    const c=-(ax*dx+ay*dy+az*dz)/d; e+=em*hg(c)*Math.exp(-sig*d)/d2; } }
  sum+=e*sig*Math.exp(-sig*t)*dt; }
 out[j*W+i]=sum; }
const s=[...out].sort((a,b)=>a-b), wht=s[Math.floor(W*H*.985)];
const b=Buffer.alloc(W*H*3); for(let i=0;i<W*H;i++){const v=Math.pow(Math.min(1,out[i]/wht),.55);b[i*3]=20+165*v;b[i*3+1]=16+130*v;b[i*3+2]=10+45*v;}
fs.writeFileSync(name+'.ppm',Buffer.concat([Buffer.from(`P6\n${W} ${H}\n255\n`),b]));
const lum=(x,y)=>{let a=0;for(let q=-2;q<=2;q++)a+=out[y*W+x+q];return a/5};
let r=name.padEnd(16); for(const y of[84,70,55,40,20,6]){let mi=117,m=1e9;for(let x=95;x<140;x++){const v=lum(x,y);if(v<m){m=v;mi=x}}let M=0,xm=0;for(let x=mi;x<W-3;x++){const v=lum(x,y);if(v>M){M=v;xm=x}}let h=mi;while(h<xm&&lum(h,y)<(m+M)/2)h++;r+=` | ${h-mi}px ${(m/M).toFixed(2)}`}
console.log(r);

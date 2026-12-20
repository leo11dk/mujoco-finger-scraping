"""Render sampled MuJoCo states with the same profile camera for each model."""
from functools import lru_cache
import os
import subprocess
import shutil

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from model import build
from experiment import HZ, phases, angles

W,H,FPS = 1920,1080,25
BG, PANEL, RULE = '#07101d', '#0b1624', '#24374a'
FG, MUTED, ACC = '#f0f6fc', '#a7bacd', '#ffae61'
JOINT = ['#37e3cc','#55b9ff','#d69aff']
CASES = ['#8d9eb0', '#f6d19b', *JOINT]
NAMES = ['독립 구동', '기준 강성', 'J1 강성 감소', 'J2 강성 감소', 'J3 강성 감소']


@lru_cache(None)
def font(size, bold):
    face = os.environ.get('FINGER_FONT','/System/Library/Fonts/AppleSDGothicNeo.ttc')
    return ImageFont.truetype(face,size,index=(6 if bold else 2) if 'AppleSD' in face else 0)


def text(d, x,y, value, size=26, color=FG, bold=False, anchor='lm'):
    d.text((x,y), value, fill=color, font=font(size,bold),anchor=anchor)


def panel(d, x,y,w,h):
    d.rounded_rectangle((x,y,x+w,y+h),radius=20,fill=PANEL,outline=RULE,width=2)


def label(d, x,y, title, color, sz=32):
    d.rounded_rectangle((x,y-14,x+7,y+14),3,fill=color)
    text(d,x+22,y+1,title,sz,FG,True)


def header(d, c, scene, t):
    end = phases(c)
    title = ['두 가지 구동 방식의 공중 굽힘', '관절 하나의 강성을 낮추면'][scene]
    text(d,46,35,f'PHASE 1    /    0{scene+1}     •     MuJoCo 4',21,JOINT[0],True)
    text(d,45,85,title,45,FG,True)
    info = ('베이스 고정     /     45 · 30 · 25 mm     /     중력 적용' if not scene else
            f"1모터 텐던     /     강성 {100*(1-c['soft_factor']):g}% 감소     /     최대 감김 {c['demo']['peak_mm']:g} mm")
    text(d,685,83,info,25,MUTED)
    status = ['시작 자세','굽힘','유지','복귀','이완'][min(4,np.searchsorted(end,t,side='right'))]
    text(d,1680,47,status,27,ACC,True,'rm')
    text(d,1874,47,f'{t:0.2f} s',29,FG,True,'rm')
    d.rounded_rectangle((1440,79,1874,86),3,fill=RULE)
    d.rounded_rectangle((1440,79,1440+434*t/end[-1],86),3,fill=ACC)


def trace(d, x,y,w,h, a, i, ymax, edges):
    end = edges[-1]
    b, c = [x+w*u/end for u in edges[1:3]]
    d.rectangle((b,y,c,y+h),fill='#14283a')
    for level in (0, ymax//2, ymax):
        yy = y+h*(1-level/ymax)
        d.line((x,yy,x+w,yy),fill=RULE,width=2)
        text(d,x-12,yy,f'{level}°',19,MUTED,anchor='rm')
    for t in np.arange(0,end+.01,1):
        text(d,x+w*t/end,y+h+23,f'{t:g}',19,MUTED,anchor='mm')
    for j in reversed(range(3)):
        pts = [(x+w*u/(len(a)-1),y+h*(1-a[u,j]/ymax)) for u in range(0,i+1,2)]
        pts.append((x+w*i/(len(a)-1),y+h*(1-a[i,j]/ymax)))
        d.line(pts,fill=JOINT[j],width=4,joint='curve')
        xx,yy=pts[-1]
        d.ellipse((xx-5,yy-5,xx+5,yy+5),fill=JOINT[j])
    xx=x+w*i/(len(a)-1)
    d.line((xx,y,xx,y+h),fill='#dde7ef',width=1)


class Poses:
    def __init__(self,c):
        self.renderers = {}
        self.cache = {}
        for mode in ('rigid','tendon'):
            m = build(c,mode)
            self.renderers[mode] = (m,mj.MjData(m),mj.Renderer(m,height=588,width=888))

    def get(self, name, q, size):
        mode = 'rigid' if name=='rigid' else 'tendon'
        key = (mode,*np.round(q,3))
        # Reuse settled poses, including the nominal trial shown in both scenes.
        if key not in self.cache:
            m,d,r = self.renderers[mode]
            d.qpos[:] = np.radians(q)
            mj.mj_forward(m,d)
            r.update_scene(d,camera='profile')
            im = Image.fromarray(r.render())
            if len(self.cache) >= 48:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = im
        return self.cache[key].resize(size,Image.Resampling.LANCZOS)

    def close(self):
        for _,_,r in self.renderers.values():
            r.close()


def frame(c,runs,qs,poses,scene,i):
    img = Image.new('RGB',(W,H),BG)
    d = ImageDraw.Draw(img)
    header(d,c,scene,i/HZ)
    if scene == 0:
        for n,name in enumerate(('rigid','reference')):
            x,y = 45+927*n,128
            panel(d,x,y,903,900)
            label(d,x+30,y+46,['Fully rigid   /   관절별 위치 제어','1모터 텐던   /   수동 복귀 스프링'][n],CASES[n])
            r = runs[name]
            ctrl = (f"목표각   {'  /  '.join(format(r[f'target{j}_deg'][i],'.1f')+'°' for j in range(1,4))}"
                    if n==0 else f"감김 명령   {r['pull_cmd_mm'][i]:.1f} mm       경로 단축   {r['shortening_mm'][i]:.1f} mm       장력   {r['tension_N'][i]:.2f} N")
            text(d,x+53,y+92,ctrl,24,MUTED)
            img.paste(poses.get(name,qs[name][i],(752,498)),(x+76,y+118))
            for j,v in enumerate(qs[name][i]):
                text(d,x+174+j*273,y+657,f'J{j+1}    {v:.1f}°',32,JOINT[j],True,'mm')
            trace(d,x+89,y+712,757,126,qs[name],i,50,phases(c))
            text(d,x+864,y+861,'s',19,MUTED)
        text(d,48,1057,'음영은 목표 입력을 유지하는 구간입니다. 두 모델의 입력 단위와 목표값은 서로 다릅니다.',21,MUTED)
    else:
        for n,name in enumerate(('reference','soft_J1','soft_J2','soft_J3')):
            x,y = 45+927*(n%2),128+464*(n//2)
            panel(d,x,y,903,443)
            r = runs[name]
            img.paste(poses.get(name,qs[name][i],(552,366)),(x+15,y+66))
            label(d,x+28,y+42,NAMES[n+1],CASES[n+1],31)
            text(d,x+546,y+45,f"장력   {r['tension_N'][i]:.2f} N",24,ACC,True,'rm')
            d.line((x+570,y+29,x+570,y+410),fill=RULE,width=2)
            text(d,x+604,y+53,'관절',22,MUTED)
            text(d,x+734,y+53,'강성',22,MUTED,anchor='rm')
            text(d,x+863,y+53,'굽힘각',22,MUTED,anchor='rm')
            for j,v in enumerate(qs[name][i]):
                yy=y+113+j*78
                if j==n-1:
                    d.rounded_rectangle((x+588,yy-30,x+883,yy+31),9,fill='#203248')
                text(d,x+604,yy,f'J{j+1}',27,JOINT[j],True)
                text(d,x+734,yy,f"{r[f'k{j+1}_Nm_rad'][i]:.2f}",26,FG,anchor='rm')
                text(d,x+864,yy,f'{v:.1f}°',32,JOINT[j],True,'rm')
            d.line((x+600,y+318,x+866,y+318),fill=RULE,width=2)
            text(d,x+600,y+351,'손끝 위치   X, Z  (mm)',22,MUTED)
            text(d,x+600,y+392,f"({r['tip_x_mm'][i]:.1f},   {r['tip_z_mm'][i]:.1f})",29,FG,True)
        text(d,46,1057,f"감김 명령   {runs['reference']['pull_cmd_mm'][i]:.1f} mm",22,ACC,True)
        text(d,401,1057,'강성 단위   N·m/rad      /      손끝 좌표의 원점은 J1 축입니다. 아래로 굽히면 Z가 감소합니다.',21,MUTED)
    return img


def chart(c,runs,qs,folder):
    img = Image.new('RGB',(1920,1236),BG)
    d = ImageDraw.Draw(img)
    text(d,54,49,'PHASE 1     /     공중 굽힘 실험',24,JOINT[0],True)
    text(d,52,111,'손끝 궤적과 관절별 굽힘각',48,FG,True)
    text(d,1862,111,'고정 베이스      /      J1 기준 좌표      /      중력 적용',26,MUTED,False,'rm')
    panel(d,48,174,881,942)
    label(d,83,225,'손끝이 지나간 경로',ACC)
    text(d,884,227,'X, Z  (mm)',25,MUTED,anchor='rm')
    x,y,scale = 153,305,6.56
    for u in range(0,101,20):
        for a,b,a2,b2 in [(x+u*scale,y,x+u*scale,y+100*scale),(x,y+u*scale,x+scale*100,y+u*scale)]:
            d.line((a,b,a2,b2),fill=RULE,width=2)
        text(d,x+u*scale,y+scale*100+28,str(u),22,MUTED,anchor='mm')
        text(d,x-15,y+scale*u,str(-u),22,MUTED,anchor='rm')
    text(d,x-8,y-31,'Z',24,MUTED,True,'rm')
    text(d,x+100*scale+32,y+100*scale,'X',24,MUTED,True)
    stop = round(phases(c)[2]*HZ)
    for n, (name,r) in enumerate(runs.items()):
        path = [(x+a*scale,y-b*scale) for a,b in zip(r['tip_x_mm'],r['tip_z_mm'])]
        d.line(path[:stop+1], fill=CASES[n], width=5, joint='curve')
        px,py=path[stop]
        d.ellipse((px-9,py-9,px+9,py+9),fill=CASES[n],outline=BG,width=2)

    text(d,90,1059,'점과 아래 수치는 유지 구간이 끝날 때의 손끝 위치입니다. 복귀 경로는 생략했습니다.',21,MUTED)
    for j in range(3):
        a,b=952,174+320*j
        panel(d,a,b,920,302)
        label(d,a+34,b+43,f'J{j+1} 굽힘각',JOINT[j],28)
        text(d,a+876,b+44,'시간  (s)',22,MUTED,anchor='rm')
        left,top,w,h = a+98,b+93,753,149
        end=phases(c)
        d.rectangle((left+end[1]/end[-1]*w,top,left+end[2]/end[-1]*w,top+h),fill='#172a3f')
        for q in (0,35,70):
            yy=top+h*(1-q/70)
            d.line((left,yy,left+w,yy),fill=RULE,width=2)
            text(d,left-14,yy,f'{q}°',20,MUTED,anchor='rm')
        for t in range(int(end[-1])+1):
            text(d,left+w*t/end[-1],top+h+27,str(t),21,MUTED,anchor='mm')
        for n,(name,q) in enumerate(qs.items()):
            pts=[(left+w*i/(len(q)-1),top+h*(1-q[i,j]/70)) for i in range(0,len(q),2)]
            d.line(pts, fill=CASES[n],width=4,joint='curve')
    for n,name in enumerate(NAMES):
        xx=84+351*n
        d.rounded_rectangle((xx,1155,xx+40,1161),3,fill=CASES[n])
        text(d,xx+58,1158,name,24,FG,True)
        r = list(runs.values())[n]
        text(d,xx+58,1198,f"({r['tip_x_mm'][stop]:.1f},  {r['tip_z_mm'][stop]:.1f}) mm",22,CASES[n],True)
    img.save(folder/'trajectories.png')


def render(c,runs,out):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required for --video')
    qs = {name:angles(r) for name,r in runs.items()}
    chart(c,runs,qs,out)
    poses = Poses(c)
    target = out/'phase1.mp4'
    movie = out/'phase1.tmp.mp4'
    try:
        hold = round((phases(c)[2]-.04)*HZ)
        for scene, name in enumerate(('drives','stiffness')):
            frame(c,runs,qs,poses,scene,hold).save(out/(name+'.png'))
        cmd=[ffmpeg,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
             '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','16',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for scene in (0,1):
                print('Rendering scene',scene+1,flush=True)
                for n in range(round(phases(c)[-1]*FPS)):
                    img = frame(c,runs,qs,poses,scene,round(n*HZ/FPS))
                    proc.stdin.write(img.tobytes())
        if proc.returncode:
            raise RuntimeError(f'ffmpeg exited with {proc.returncode}')
        movie.replace(target)
    finally:
        poses.close()

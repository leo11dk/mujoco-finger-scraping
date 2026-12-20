from functools import lru_cache
import os
import subprocess
import shutil

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from model import build, STEP
from experiment import summarize, phases

W,H,FPS = 1920,1080,25
BG, PANEL, RULE = '#07101d', '#0b1624', '#24374a'
FG, MUTED, ACC = '#f0f6fc', '#a7bacd', '#ffae61'
JOINT = ['#37e3cc','#55b9ff','#d69aff']
CASES = ['#d7e2f5', '#f6d19b', *JOINT]
NAMES = ['독립 구동', '기준 강성', 'J1 완화', 'J2 완화', 'J3 완화','J1 강화','J2 강화','J3 강화']
CASES += JOINT
NORMAL, SHEAR = '#61e1c3','#ffab6c'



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


def window(a, seconds=.02):
    # Centred moving average for visual clarity. Numerical metrics use unfiltered data.
    n=round(seconds/(2*STEP))
    z=np.cumsum(np.r_[0,np.pad(a,(n,n),mode='edge')])
    return (z[2*n+1:]-z[:-(2*n+1)])/(2*n+1)


def arrow(d,x,y,dx,dy,color):
    length=np.hypot(dx,dy)
    if length<4:
        return
    ax,ay=dx/length,dy/length
    sx,sy=x+dx,y+dy
    d.line((x,y,sx,sy),fill=color,width=4)
    w=min(8,length*.45)
    d.polygon([(sx,sy),(sx-w*(ax+.55*ay),sy-w*(ay-.55*ax)),
                        (sx-w*(ax-.55*ay),sy-w*(ay+.55*ax))],fill=color)


def samples(c,runs):
    for n,r in runs.items():
        r['normal']=window(r['Fn_N'])
        r['shear']=window(r['Fx_N'])
        r['abs_shear']=window(r['Ft_N'])
        r['q']=np.deg2rad(np.column_stack([r[f'J{i}_deg'] for i in range(1,4)]))


class Cameras:
    def __init__(self,c):
        self.items={}
        for mode in ('rigid','tendon'):
            m=build(c,mode)
            self.items[mode]=m,mj.MjData(m),mj.Renderer(m, height=588, width=840)

    def close(self):
        for m,d,r in self.items.values():
            r.close()

    def view(self,trial,i,close,color):
        m,d,renderer=self.items['rigid' if 'target1_deg' in trial else 'tendon']
        d.qpos[:]=trial['q'][i]
        mj.mj_forward(m,d)
        cam='detail' if close else 'profile'
        renderer.update_scene(d,camera=cam)
        im=Image.fromarray(renderer.render())
        g=ImageDraw.Draw(im)
        x,z,span=(49,43,115) if close else (5,54,154)
        def xy(a,b):
            return (420+(a-x)*588/span,294+(z-b)*588/span)
        # Camera target and orthographic span are identical to the MJCF definition.
        path=[xy(a,b) for a,b in zip(trial['tip_x_mm'][:i+1:40],trial['tip_z_mm'][:i+1:40])]
        end=xy(trial['tip_x_mm'][i],trial['tip_z_mm'][i])
        path.append(end)
        g.line(path,color,width=4,joint='curve')
        px,py=end
        g.ellipse((px-6,py-6,px+6,py+6),fill=color,outline=BG,width=2)
        if trial['loaded'][i]:
            x0,y0=xy(trial['cop_x_mm'][i],0)
            arrow(g,x0,y0,0,-min(165,75*trial['normal'][i]),NORMAL)
            arrow(g,x0,y0,np.clip(75*trial['shear'][i],-120,120),0,SHEAR)
            g.ellipse((x0-5,y0-5,x0+5,y0+5),fill=FG)
        for a in range(-80,110,20):
            xx,yy=xy(a,0)
            if 25<xx<810:
                text(g,xx,yy+34,str(a),19,'#bed3e7',False,'mm')
        return im


def forcegraph(d,x,y,w,h,r,i):
    # Same displayed scale in both panels. Peak statistics are separate.
    top=4
    bottom=-1.3
    def yy(a):
        return y+(top-a)*h/(top-bottom)
    for v in (-1,0,1,2,3,4):
        text(d,x-10,yy(v),str(v),18,MUTED,anchor='rm')
        d.line((x,yy(v),x+w,yy(v)),fill='#41566f' if v==0 else RULE,width=2)
    t=r['time_s']
    for a in np.arange(0,t[-1]+.01):
        text(d,x+w*a/t[-1],y+h+20,str(int(a)),19,MUTED,anchor='mm')
    for vals,col in ((r['normal'],NORMAL),(r['shear'],SHEAR)):
        jj=np.r_[np.arange(0,i,16),i]
        d.line(list(zip(x+w*t[jj]/t[-1],yy(np.clip(vals[jj],bottom,top)))),fill=col,width=4)
    xx=x+w*t[i]/t[-1]
    d.line((xx,y,xx,y+h),fill=FG,width=2)


def frame(c,runs,cams,scene,i):
    img=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(img)
    times=phases(c)
    t=i*STEP
    title=['독립 구동과 1모터 텐던','한 관절의 강성을 절반으로 낮추면','한 관절의 강성을 두 배로 높이면'][scene]
    text(d,44,34,f'PHASE 2     /     0{scene+1}      •      MuJoCo 4',21,JOINT[0],True)
    text(d,42,84,title,43,FG,True)
    text(d,828,82,f"베이스 {c['base_height_mm']:g} mm     /     마찰계수 {c['surface']['friction']:.2f}     /     긁는 방향  ←",24,MUTED)
    status=['대기','접근 · 긁기','유지','복귀','이완'][min(4,np.searchsorted(times,t,side='right'))]
    text(d,1718,48,status,26,ACC,True,'rm')
    text(d,1875,48,f'{t:.2f} s',30,FG,True,'rm')
    d.rounded_rectangle((1450,81,1874,86),3,fill=RULE)
    d.rounded_rectangle((1450,81,1450+424*t/times[-1],86),3,fill=ACC)
    inds=[[0,1],[1,2,3,4],[1,5,6,7]][scene]
    for n,idx in enumerate(inds):
        name=list(runs)[idx]
        r=runs[name]
        x=44+(n%2)*927
        y=128+(n//2)*461
        color=CASES[idx]
        render=cams.view(r,i,scene!=0,color)
        if not scene:
            panel(d,x,y,904,896)
            label(d,x+31,y+41,['Fully rigid    /    관절별 위치 제어','1모터 텐던    /    기준 강성'][n],color,30)
            status='패드 접촉' if r['loaded'][i] else '비접촉'
            text(d,x+867,y+42,status,26,NORMAL if r['loaded'][i] else MUTED,True,'rm')
            img.paste(render.resize((764,535),Image.Resampling.LANCZOS),(x+70,y+77))
            for j,(s,k,col) in enumerate([('수직력','normal',NORMAL),('접선력 X','shear',SHEAR)]):
                text(d,x+66+294*j,y+651,f"{s}   {r[k][i]:.2f} N",28,col,True)
            text(d,x+845,y+651,f"손끝 X   {r['tip_x_mm'][i]:.1f} mm",24,FG,True,'rm')
            forcegraph(d,x+74,y+697,760,140,r,i)
            text(d,x+864,y+858,'s',19,MUTED)
        else:
            panel(d,x,y,904,442)
            label(d,x+27,y+39,NAMES[idx],color,30)
            k='  /  '.join(f"{r[f'k{j}_Nm_rad'][0]:.2f}" for j in (1,2,3))
            text(d,x+863,y+39,'J1 · J2 · J3      '+k+'   N·m/rad',22,MUTED,anchor='rm')
            img.paste(render.resize((504,353),Image.Resampling.LANCZOS),(x+20,y+68))
            d.line((x+545,y+75,x+545,y+410),fill=RULE,width=2)
            active=bool(r['loaded'][i])
            text(d,x+581,y+110,'패드 접촉' if active else '비접촉',24,NORMAL if active else MUTED,True)
            text(d,x+867,y+110,f"{r['pull_cmd_mm'][i]:.1f} mm 감김",21,MUTED,anchor='rm')
            last=min(i,round(times[1]/STEP)-1)
            for j,(desc,val,col) in enumerate([
                ('수직력',f"{r['normal'][i]:.2f} N",NORMAL),
                ('접선력 X',f"{r['shear'][i]:.2f} N",SHEAR),
                ('손끝 X',f"{r['tip_x_mm'][i]:.1f} mm",FG),
                ('누적 미끄럼',f"{r['slip_left_mm'][last]:.1f} mm",color)]):
                yy=y+176+67*j
                text(d,x+581,yy,desc,24,MUTED)
                text(d,x+867,yy,val,30,col,True,'rm')
    foot=('선은 손끝 궤적, 화살표는 바닥이 패드에 가하는 힘입니다. 눈금 단위는 mm입니다.' if not scene else
          '누적 미끄럼은 감는 동안 패드가 왼쪽으로 미끄러진 거리입니다. 복귀 구간은 제외합니다.')
    text(d,45,1056,foot,21,MUTED)
    text(d,1873,1056,'힘은 20 ms 이동평균     /     접촉 구간 일부 0.5배속',21,MUTED,anchor='rm')
    return img


def movie(c,runs,out):
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required.')
    samples(c,runs)
    cameras=Cameras(c)
    a,b,_,_,end=phases(c)
    slow=a+.385*(b-a)
    timeline=np.r_[np.arange(0,round(slow*FPS))/FPS,
                   slow+np.arange(round(2*(b-slow)*FPS))/(2*FPS),
                   b+np.arange(round((end-b)*FPS))/FPS]
    temp=out/'scrape.tmp.mp4'
    cmd=[ffmpeg,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','16',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    try:
        for scene,stem in enumerate(('drives','soft','stiff')):
            frame(c,runs,cameras,scene,round((b-.04)/STEP)).save(out/(stem+'.png'))
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for scene in range(3):
                print('Rendering',scene+1,flush=True)
                for t in timeline:
                    im=frame(c,runs,cameras,scene,round(t/STEP))
                    proc.stdin.write(im.tobytes())
        if proc.returncode:
            raise RuntimeError('ffmpeg error')
        temp.replace(out/'scrape.mp4')
    finally:
        cameras.close()

"""Figures from saved full-rate samples. No decimation before force filtering."""
import numpy as np
from render import (Image,ImageDraw, text, label, FG, BG, PANEL, MUTED, RULE, ACC, CASES,
                    NAMES, samples,NORMAL,SHEAR,panel)
from experiment import summarize
from motion import phases


def sheet(w,h,title,sub):
    img=Image.new('RGB',(w,h),BG)
    d=ImageDraw.Draw(img)
    text(d,52,44,'PHASE 2     /     고정 베이스 손가락     •     MuJoCo 4',23,NORMAL,True)
    text(d,50,102,title,47,FG,True)
    text(d,w-53,103,sub,24,MUTED,anchor='rm')
    return img,d


def overview(c,runs,out):
    img,d=sheet(1920,1110,'바닥을 얼마나 길게, 얼마나 세게 긁었나',
                f"높이 {c['base_height_mm']:g} mm     /     마찰계수 {c['surface']['friction']:.2f}     /     텐던 {c['demo']['peak_mm']:g} mm")
    headings=[(77,'조건','lm'),(434,'J1   /   J2   /   J3','mm'),(731,'접촉 중 손끝 X  (mm)','mm'),
              (1110,'패드 미끄럼  (mm)','mm'),(1431,'평균 수직력  (N)','mm'),(1730,'평균 접선력  (N)','mm')]
    for x,title,anchor in headings:
        text(d,x,185,title,24,MUTED,True,anchor)
    tx=lambda u:596+(u-30)*6.1
    for u in range(30,81,10):
        text(d,tx(u),230,str(u),19,MUTED,anchor='mm')
    for i,(name,r) in enumerate(runs.items()):
        row=summarize(c,name,r)
        yy=291+83*i+int(i>=2)*13+int(i>=5)*13
        fill=PANEL if i!=1 else '#1b2c3a'
        d.rounded_rectangle((48,yy-37,1872,yy+37),10,fill=fill)
        label(d,76,yy,NAMES[i],CASES[i],27)
        k='   /   '.join(f"{r[f'k{j}_Nm_rad'][0]:.2f}" for j in (1,2,3)) if i else '수동 스프링 없음'
        text(d,423,yy,k,22,FG,anchor='mm')
        for u in range(30,81,10):
            d.line((tx(u),yy-24,tx(u),yy+24),fill=RULE,width=2)
        active=row['loaded_s']>0
        if active:
            start,end=tx(row['tip_x_first_mm']),tx(row['tip_x_last_mm'])
            d.line((start,yy,end+5,yy),fill=CASES[i],width=5)
            d.ellipse((start-6,yy-6,start+6,yy+6),fill=CASES[i])
            d.polygon([(end,yy),(end+14,yy-9),(end+14,yy+9)],fill=CASES[i])
        else:
            text(d,745,yy,'접촉 없음',23,MUTED,True,'mm')
        for x,w,key,col,limit,digits in [(989,176,'slip_left_mm',CASES[i],32,1),
                                          (1310,159,'Fn_loaded_mean_N',NORMAL,1.6,2),
                                          (1612,141,'Ft_loaded_mean_N',SHEAR,.5,2)]:
            v=row[key]
            d.rounded_rectangle((x,yy-6,x+w,yy+6),5,fill=RULE)
            if v:
                d.rounded_rectangle((x,yy-6,x+w*v/limit,yy+6),5,fill=col)
            text(d,x+w+79,yy,'—' if v is None else f'{v:.{digits}f}',27,FG,True,'rm')
    text(d,54,995,'화살표는 손끝 기준점의 첫 접촉부터 마지막 접촉까지를 잇습니다. 패드 미끄럼은 접촉 중 패드 표면의 왼쪽 속도를 적분한 값입니다.',23,MUTED)
    text(d,54,1045,'강성 단위  N·m/rad      /      힘은 전진 중 수직력이 0.02 N 이상인 시점의 평균 크기입니다. 유지와 복귀는 제외했습니다.',23,MUTED)
    img.save(out/'results.png')


def plot(d,box,runs,ids,xkey,ykey,xticks,yticks,keylabel,unit,endidx=None,xfloor=None,shade=None):
    x,y,w,h=box
    panel(d,x,y,w,h)
    text(d,x+34,y+40,keylabel,26,FG,True)
    text(d,x+w-30,y+40,unit,21,MUTED,anchor='rm')
    a,b=x+87,y+76
    ww,hh=w-123,h-135
    low=yticks[0] if xfloor is None else xfloor
    xx=lambda v:a+(v-xticks[0])/(xticks[-1]-xticks[0])*ww
    yy=lambda v:b+(yticks[-1]-v)/(yticks[-1]-low)*hh
    if shade:
        d.rectangle((xx(shade[0]),b,xx(shade[1]),b+hh),fill='#182b40')
    for u in xticks:
        d.line((xx(u),b,xx(u),b+hh),fill=RULE,width=1)
        text(d,xx(u),b+hh+25,f'{u:g}',19,MUTED,anchor='mm')
    for u in yticks:
        d.line((a,yy(u),a+ww,yy(u)),fill=RULE if u!=0 else '#486079',width=2)
        text(d,a-13,yy(u),f'{u:g}',19,MUTED,anchor='rm')
    for idx in ids:
        r=list(runs.values())[idx]
        xv,yv=r[xkey][:endidx],r[ykey][:endidx]
        sel=np.where((xv>=xticks[0])&(xv<=xticks[-1])&(yv>=low)&(yv<=yticks[-1]))[0]
        if not len(sel):
            continue
        for group in np.split(sel,np.flatnonzero(np.diff(sel)>1)+1):
            if len(group)<2:
                continue
            stride=max(1,len(group)//1200)
            p=np.r_[group[::stride],group[-1]]
            pts=list(zip(xx(xv[p]),yy(yv[p])))
            d.line(pts,fill=CASES[idx],width=4 if idx!=0 else 3,joint='curve')
            if xkey=='tip_x_mm' and group[-1]==len(xv)-1:
                px,py=pts[-1]
                d.ellipse((px-6,py-6,px+6,py+6),outline=BG,width=1,fill=CASES[idx])


def legend(d,x,y,ids,step,labels):
    for j,(idx,s) in enumerate(zip(ids,labels)):
        a=x+j*step
        d.rounded_rectangle((a,y-3,a+31,y+3),3,fill=CASES[idx])
        text(d,a+43,y,s,21,FG,True)


def comparison(c,runs,out):
    img,d=sheet(1920,1480,'접촉 전후의 손끝 궤적과 힘','전진 구간 확대     /     손끝은 왼쪽으로 이동')
    ix=np.searchsorted(runs['rigid']['time_s'],phases(c)[1],side='right')
    for j,ids in enumerate(([0,1,2,3,4],[0,1,5,6,7])):
        x=48+925*j
        title=['한 관절만 0.09 N·m/rad','한 관절만 0.36 N·m/rad'][j]
        text(d,x+15,176,title,30,FG,True)
        labels=['독립 구동','기준 1M']+[NAMES[i] for i in ids[2:]]
        legend(d,x+24,229,ids,174,labels)
        plot(d,(x,270,901,373),runs,ids,'tip_x_mm','tip_z_mm',range(30,91,10),[0,3,6,9,12],
             '손끝 높이 Z  (mm)','가로축   X  (mm)',ix,-.4)
        plot(d,(x,661,901,350),runs,ids,'time_s','normal',np.arange(1.4,3.01,.2),[0,.55,1.1,1.65,2.2],
             '수직력  (N)','가로축   시간  (s)',ix)
        plot(d,(x,1029,901,350),runs,ids,'time_s','abs_shear',np.arange(1.4,3.01,.2),[0,.16,.32,.48,.64],
             '접선력 크기  (N)','가로축   시간  (s)',ix)
    text(d,51,1420,'기준 1M의 관절 강성은 모두 0.18 N·m/rad입니다. 점은 전진 종료 위치입니다. 손끝은 패드 끝면 중심선의 고정점이어서 접촉 중에도 높이가 달라집니다.',22,MUTED)
    text(d,51,1456,'그래프의 힘은 20 ms 이동평균입니다. 독립 구동과 기준 1M은 손끝 경로가 일부 겹칩니다.',21,MUTED)
    img.save(out/'comparison.png')


def cycle(c,runs,out):
    img,d=sheet(2240,2250,'접근부터 복귀까지의 전체 궤적','시간 단위  s     /     음영은 입력 유지 구간')
    specs=[('tip_x_mm','손끝 X  (mm)',[30,50,70,90,110]),
           ('tip_z_mm','손끝 높이 Z  (mm)',[0,20,40,60,80]),
           ('normal','수직력  (N)',[0,1,2,3,4]),('shear','접선력 X  (N)',[-1.2,-.6,0,.6,1.2]),
           ('J1_deg','J1 각도  (°)',[0,10,20,30,40]),('J2_deg','J2 각도  (°)',[0,20,40,60,80]),
           ('J3_deg','J3 각도  (°)',[0,20,40,60,80])]
    for col,ids in enumerate(([0,1],[1,2,3,4],[1,5,6,7])):
        x=47+722*col
        legend(d,x+16,181,ids,168,['기준 1M' if i==1 else NAMES[i] for i in ids])
        for row,(key,title,ticks) in enumerate(specs):
            plot(d,(x,225+279*row,701,263),runs,ids,'time_s',key,list(range(7)),ticks,title,
                 '시간  (s)',xfloor=-.5 if key=='tip_z_mm' else None,shade=phases(c)[1:3].tolist())
    text(d,52,2205,'힘은 20 ms 이동평균으로 표시했습니다. 접선력 X는 바닥이 패드에 가하는 힘이며 왼쪽으로 긁을 때 대체로 양수입니다.',23,MUTED)
    img.save(out/'cycle.png')


def charts(c,runs,out):
    samples(c,runs)
    overview(c,runs,out)
    comparison(c,runs,out)
    cycle(c,runs,out)

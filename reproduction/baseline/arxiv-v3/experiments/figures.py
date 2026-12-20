"""Vector figures. Run after utility/replay.py. Requires licensed Times New Roman."""
import json, os
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
here=Path(__file__).resolve().parent
out=here.parent/'source'/'figures'
out.mkdir(exist_ok=True,parents=True)
fonts=Path(os.environ.get("TNR_DIR","C:/Windows/Fonts"))
for name,f,face in [('r','times','TimesNewRomanPSMT'),('b','timesbd','TimesNewRomanPS-BoldMT')]:
    font=TTFont(name, str(fonts/(f+'.ttf')))
    assert font.face.name.decode()==face
    pdfmetrics.registerFont(font)
ink='#241B29'
purple='#660874'
medium='#9150A1'
light='#F5EDF7'
grey='#655F69'
grid='#DBD5DD'
white='#FFFFFF'
def start(file,title,w,h):
    global c
    c=Canvas(str(out/(file+'.pdf')),pagesize=(w,h),invariant=1,initialFontName='r',initialFontSize=10)
    c.setTitle(title)
    c.setAuthor("Sixian Zeng")
    c.setLineJoin(1)
    c.setLineCap(1)
def text(x,y,t,sz=10,bold=False,color=ink,align='c'):
    c.setFont('b' if bold else 'r',sz)
    c.setFillColor(HexColor(color))
    {'c':c.drawCentredString,'r':c.drawRightString,'l':c.drawString}[align](x,y,t)
def stroke(x,y,x1,y1,color=purple,width=1.15,dash=()):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.setDash(list(dash))
    c.line(x,y,x1,y1)
def node(x,y,t,off=False):
    col=grey if off else purple
    c.setFillColor(HexColor('#F3F2F3' if off else light))
    c.setLineWidth(.65);c.setStrokeColor(HexColor(col));c.setDash([])
    c.roundRect(x-14,y-7.2,28,14.4,5,stroke=1,fill=1)
    text(x,y-3.25,t,9.8,True,col)
def trees():
    start('trees','Two trees for the same four probabilities',458,148)
    for right,base in [(False,11),(True,255)]:
        a,b,u,v=[base+24+48*i for i in range(4)]
        mid=(a+v)/2
        text(mid,138,'(b)   Huffman' if right else '(a)   Two pairs',11.6,True)
        def split(x,y,j,y1,k,y2,drop=None):
            yy=y-13.5
            stroke(x,y,x,yy)
            for z,t in [(j,y1),(k,y2)]:
                opt=(grey,1,(3,2.6)) if z==drop or drop=='all' else (purple,1.25,())
                stroke(x,yy,z,yy,*opt)
                stroke(z,yy,z,t,*opt)
        if right:
            x=(u+v)/2; y=(b+x)/2; z=(a+y)/2
            split(z,119,a,40,y,91)
            split(y,91,b,40,x,63)
            split(x,63,u,40,v,40,v)
            node(z,119,'1');node(y,91,'.34');node(x,63,'.10')
        else:
            x,y=(a+b)/2,(u+v)/2
            split(mid,119,x,84,y,84,y)
            split(x,84,a,40,b,40)
            split(y,84,u,40,v,40,'all')
            node(mid,119,'1');node(x,84,'.90');node(y,84,'.10',True)
        for ix,t in enumerate([a,b,u,v]):
            off=ix>=(3 if right else 2)
            col=grey if off else purple
            text(t,31,'ABCD'[ix],10.5,True,col)
            text(t,18,['.66','.24','.09','.01'][ix],10,False,ink)
            val=(['.660','.240','.100','0'] if right else ['.733','.267','0','0'])[ix]
            text(t,3,val,10.6,True,col)
        stroke(a-15,14,v+15,14,grid,.7)
    c.showPage();c.save()
def budgets():
    d=json.loads((here/'utility'/'summary.json').read_text())
    start('draws','Contributions to changes in gold hit rate',458,172)
    styles=[('new','Newly covered',medium,(4,2.5),'o'),
            ('shared','Shared',grey,(1,2),'s'),('net','Total',purple,(),'dot')]
    def mark(x,y,col,s):
        c.setLineWidth(1.1);c.setStrokeColor(HexColor(col))
        c.setFillColor(HexColor(col if s=='dot' else white));c.setDash([])
        if s=='s':c.rect(x-2,y-2,4,4,stroke=1,fill=1)
        else:c.circle(x,y,2.1,stroke=1,fill=1)
    for x,(_,lab,col,ds,s) in zip([85,208,306],styles):
        stroke(x,165,x+24,165,col,1.6,ds);mark(x+12,165,col,s)
        text(x+30,162,lab,10.2,False,ink,'l')
    for l,m,title,ticks in [(37,'qwen15','(a)   Qwen',[-.3,-.15,0,.15,.3,.45]),
                             (270,'lfm12','(b)   LFM',[-1.2,-.6,0,.6,1.2,1.8,2.4])]:
        x=lambda i:l+19.5*(i-1)
        y=lambda a:33+95*(a-ticks[0])/(ticks[-1]-ticks[0])
        text(l+88,142,title,11.5,True)
        for t in ticks:
            text(l-6,y(t)-3.1,('0' if not t else f'{t:g}'.replace('-','−')),9.25,False,grey,'r')
            stroke(x(1)-1,y(t),x(10)+1,y(t),grey if t==0 else grid, .85 if t==0 else .45)
        for i in range(1,11):
            text(x(i),19,str(i),9.2,False,grey)
        text(l+87.75,3,'Independent draws',10.4)
        for k,lab,col,ds,s in styles:
            pts=[(x(i),y(d[m][str(i)][k][0])) for i in range(1,11)]
            for u,v in zip(pts,pts[1:]):
                stroke(*u,*v,col,1.8 if s=='dot' else 1.3,ds)
            for a,b in pts:mark(a,b,col,s)
    c.showPage();c.save()
if __name__=='__main__':
    trees()
    budgets()

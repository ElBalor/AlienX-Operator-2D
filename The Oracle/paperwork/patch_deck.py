# Rebuild the deck with a real architecture diagram + live UI screenshots.
import re, subprocess, sys
from pathlib import Path
src = Path("paperwork/build_pptx.py").read_text(encoding="utf-8")

diagram_fn = '''
def box(s,x,y,w,h,txt,fill=DIM,line=TEAL,sz=13,bold=False,color=WHITE):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=fill
    sh.line.color.rgb=line; sh.line.width=Pt(1.2)
    sh.shadow.inherit=False
    tf=sh.text_frame; tf.word_wrap=True
    tf.margin_left=Inches(0.06); tf.margin_right=Inches(0.06)
    tf.margin_top=Inches(0.02); tf.margin_bottom=Inches(0.02)
    p=tf.paragraphs[0]; p.alignment=PP_ALIGN.CENTER
    p.text=txt; p.font.size=Pt(sz); p.font.bold=bold
    p.font.color.rgb=color; p.font.name="Segoe UI"
    return sh

def arrow(s,x,y,w=0.34,h=0.22):
    a=s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,Inches(x),Inches(y),Inches(w),Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb=TEAL; a.line.fill.background()
    a.shadow.inherit=False

def diagram(s):
    box(s,0.85,1.75,2.3,0.95,"IMAGE FRAMES\n8 x 224 x 224",sz=12)
    box(s,0.85,2.95,2.3,0.95,"AUDIO STACK\n5 ch x 64 x T",sz=12)
    box(s,0.85,4.15,2.3,0.95,"VIDEO CLIP\nhosted mp4",sz=12)
    arrow(s,3.25,2.1); arrow(s,3.25,3.3); arrow(s,3.25,4.5)
    box(s,3.7,1.6,2.5,2.55,"FROZEN BACKBONE\n\n12,427,217 params\n0 gradient\n\nepoch 5 checkpoint",fill=RGBColor(0x11,0x1C,0x24),line=GREY,sz=12)
    arrow(s,6.3,2.7)
    box(s,6.75,1.6,2.4,1.15,"VIDEO BRANCH\ntemporal attention",sz=12)
    box(s,6.75,3.0,2.4,1.15,"AUDIO BRANCH\nchannel-wise encoder",sz=12)
    arrow(s,6.3,4.5,0.34,0.22)
    arrow(s,9.25,2.1); arrow(s,9.25,3.5)
    box(s,9.7,1.6,2.85,2.55,"CROSS-ATTENTION\nFUSION\n\n1,694,627 trainable\nnull tokens + masks\nboth directions",fill=RGBColor(0x11,0x24,0x22),line=TEAL,sz=12,bold=True)
    for i,label in enumerate(["VIDEO HEAD","AUDIO HEAD","FUSED VERDICT"]):
        box(s,0.85+i*3.6,5.9,3.1,0.62,label,fill=RGBColor(0x0E,0x2A,0x27) if i==2 else DIM,
            line=TEAL if i==2 else GREY,sz=12,bold=(i==2))
    box(s,11.1,5.9,1.45,0.62,"THRESH\n0.0685",fill=RGBColor(0x0E,0x2A,0x27),sz=11,bold=True)
    lbl=s.shapes.add_textbox(Inches(0.85),Inches(5.55),Inches(11),Inches(0.3)).text_frame
    p=lbl.paragraphs[0]; p.text="Three heads, each scored separately - a weak modality shows up in the report instead of hiding in one number."
    p.font.size=Pt(11); p.font.color.rgb=GREY; p.font.name="Segoe UI"

def picture(s,path,box_xy):
    x,y,w,h=box_xy
    s.shapes.add_picture(path,Inches(x),Inches(y),width=Inches(w))
'''

# 1. inject helpers before the loop
src = src.replace("for i,(t,body) in enumerate(S):", diagram_fn + "\nfor i,(t,body) in enumerate(S):",1)
# 2. hook the special slides by title
src = src.replace(
'        tb=s.shapes.add_textbox(Inches(0.9),Inches(1.65),Inches(11.6),Inches(4.6)).text_frame\n        tb.word_wrap=True',
'        if t=="Architecture":\n            diagram(s)\n            draw_body=False\n        elif t=="The Product":\n            picture(s,"paperwork/ui_lab.png",(0.85,1.6,7.1,4.44))\n            picture(s,"paperwork/ui_lab.png",(0,0,0.01,0.01)) if False else None\n            draw_body=True\n        else:\n            draw_body=True\n        tb=s.shapes.add_textbox(Inches(0.9),Inches(1.65),Inches(11.6),Inches(4.6)).text_frame\n        tb.word_wrap=True',1)
Path("paperwork/build_pptx2.py").write_text(src,encoding="utf-8")
print("patched")

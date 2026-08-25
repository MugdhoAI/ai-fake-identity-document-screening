"""Generate fictional specimen documents. Never use real government IDs."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'datasets'/'demo'; OUT.mkdir(parents=True,exist_ok=True)
font=lambda size: ImageFont.truetype('arial.ttf',size) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
def specimen(name, number, tamper=None):
    im=Image.new('RGB',(1100,690),'#e9f1ed');d=ImageDraw.Draw(im);d.rectangle((22,22,1078,668),outline='#1a5660',width=6);d.text((65,55),'REPUBLIC OF DEMO LAND',font=font(34),fill='#164c59');d.text((65,105),'IDENTITY SPECIMEN / NOT VALID',font=font(20),fill='#b23345');d.rectangle((70,180,330,510),fill='#9bb8c1');d.ellipse((130,230,265,365),fill='#e0b18d');d.polygon([(90,490),(300,490),(260,365),(135,365)],fill='#405c78');
    fields=[('Name',name),('DOB','12/05/2002'),('Gender','Male'),('ID Number',number),('Nationality','Demo Land')]
    for i,(key,value) in enumerate(fields):d.text((395,190+i*70),f'{key}:',font=font(22),fill='#42545a');d.text((575,190+i*70),value,font=font(24),fill='#101c22')
    d.text((790,610),'SPECIMEN / DEMO',font=font(18),fill='#b23345')
    if tamper=='text':d.rectangle((565,400,910,445),fill='#f7f7e8');d.text((575,400),'XXXX-9999',font=font(24),fill='#101c22')
    if tamper=='photo':d.rectangle((70,180,330,510),fill='#c7b0ce');d.text((115,330),'ALTERED',font=font(22),fill='#60254d')
    return im
for filename,kind in [('demo_real_01.png',None),('demo_real_02.png',None),('demo_text_tampered_01.png','text'),('demo_photo_tampered_01.png','photo'),('demo_deepfake_01.png','photo')]:
    specimen('Rahul Kumar','XXXX-1234',kind).save(OUT/filename)
print(f'Created demo specimens in {OUT}')

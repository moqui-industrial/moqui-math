"""Small offline demonstrator for the exact subset used here, not a general parser."""
import re
from pathlib import Path
import xml.etree.ElementTree as ET
root=Path(__file__).resolve().parent
def sub(expr,names):
    return re.sub(r'[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*)?',lambda m:names.get(m[0],m[0]),expr)
def expand(p):
    lines=p.read_text().splitlines()
    types={}; names={}; declarations=[]; body=[]
    bill=ET.Element('entity-facade-xml',type='seed')
    for line in lines[1:-1]:
        t=line.strip()
        if t.startswith('uses '):
            block,occ=t[5:].split(' as ')
            for a in occ.split(', '):
                assert a not in types
                types[a]=block
                ET.SubElement(bill,'moqui.math.MathModelDefComposition',mathModelDefCompositionId=p.stem+'_'+a,mathModelDefId=p.stem,toMathModelDefId=block,compositionTypeEnumId='MdctComponent',occurrenceName=a,sequenceNum=str(len(types)))
        elif t.startswith('let '): declarations.append(line)
        elif ': ' in t:
            a,bindings=t.split(': ')
            bind=dict(z.split(' = ') for z in bindings.split(', '))
            block=(root/'blocks'/(types[a]+'.math')).read_text().splitlines()
            local={}
            for l in block[1:]:
                if ' ∈ ' in l:
                    fields,shape=l.strip()[4:].split(' ∈ ')
                    for n in fields.split(', '):
                        if n in bind: local[n]=sub(bind.pop(n),names)
                        else:
                            local[n]=a+n
                            declarations.append('  let '+a+n+' ∈ '+shape)
                elif ' ≔ ' in l:
                    sym,expr=l.strip().split(' ≔ ')
                    names[a+'.'+sym]=a+sym
                    body.append('  '+a+sym+' ≔ '+sub(expr,local))
            assert not bind
        else:body.append(sub(line,names))
    assert len(types)==len(names)
    text='\n'.join([lines[0],*declarations,*body,lines[-1]])+'\n'
    assert not re.search(r'[a-z0-9]\.Y',text)
    (root/'expanded'/p.name).write_text(text)
    ET.indent(bill)
    ET.ElementTree(bill).write(root/'bill'/(p.stem+'.bill.xml'),encoding='unicode')
if __name__=='__main__':
    for p in (root/'models').glob('*.math'):expand(p)

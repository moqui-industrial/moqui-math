"""Static check for the initial Moqui Math seed. Python 3.9+, no external packages.
Usage: python verify_math_catalog.py path/to/MathData.xml [path/to/MathModelDefCategoryData.xml]
Does not check DB constraints, authorization or runtime behavior.
"""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime

def check(ok,why):
    if not ok: raise ValueError(why)

def verify(base,seed):
    doc=ET.parse(seed).getroot()
    check(doc.tag=='entity-facade-xml' and doc.get('type')=='seed','seed header')
    def rows(tag,pk,n):
        items=doc.findall(tag)
        result={a.attrib[pk]:a.attrib for a in items}
        check(len(items)==len(result)==n and all(result),tag+' count or duplicate ID')
        return result
    types=rows('moqui.basic.EnumerationType','enumTypeId',1)
    enums=rows('moqui.basic.Enumeration','enumId',6)
    check(set(types)=={'MathModelDefCategoryType'} and all(e['enumTypeId'] in types for e in enums.values()),'type')
    check(set(enums)=={'Mdcty'+x for x in ('Discipline','DesignPattern','Architecture','Task','Application','Collection')},'axes')
    key='mathModelDefCategoryId'
    tab='moqui.math.MathModelDefCategory'
    cats=rows(tab,key,52)
    edges=rows(tab+'Rollup','mathModelDefCategoryRollupId',47)
    members=rows(tab+'Member','mathModelDefCategoryMemberId',27)
    check(len(doc)==133,'unexpected records')
    check(all(c['categoryName'].strip() and c['categoryTypeEnumId'] in enums for c in cats.values()),'invalid category')
    for r in list(edges.values())+list(members.values()):
        check(datetime.fromisoformat(r['fromDate'])==datetime(2000,1,1) and not r.get('thruDate'),'seed interval')
        check(int(r['sequenceNum'])>0,'sequence')
    children=defaultdict(set)
    parents=Counter()
    for r in edges.values():
        p,c=r['parentCategoryId'],r[key]
        check(cats[p]['categoryTypeEnumId']==cats[c]['categoryTypeEnumId'],'axis mismatch')
        check(c not in children[p],'duplicate edge')
        children[p].add(c)
        parents[c]+=1
    roots=set(cats)-set(parents)
    check(len(roots)==6 and {cats[k]['categoryTypeEnumId'] for k in roots}==set(enums),'roots')
    check(parents['MdcEstimation']==2 and {'MdcBayesian','MdcControl'}=={p for p in children if 'MdcEstimation' in children[p]},'diamond')
    def descend(k,path=()):
        check(k not in path,'cycle '+str(path+(k,)))
        result={k}
        for c in children[k]:result.update(descend(c,path+(k,)))
        return result
    check(set.union(*(descend(k) for k in roots))==set(cats),'unreachable nodes')
    base=ET.parse(base).getroot()
    ids=Counter(x.get('mathModelDefId') for x in base.iter('moqui.math.MathModelDef') if x.get('modelTypeEnumId')=='MmtDesignPattern')
    table=defaultdict(set)
    for r in members.values():
        c,m=r[key],r['mathModelDefId']
        check(c in cats and ids[m]==1 and m not in table[c],'member '+c+' '+m)
        table[c].add(m)
    expected={
      'GreyBox':'Structural Hybrid','EncoderDecoder':'Structural EncoderDecoder',
      'ResidualBlock':'Structural','Ensemble':'Structural','StateEstimator':'Behavioral Estimation Estimate',
      'ModelPredictiveControl':'Behavioral Control Optimization PredictControl',
      'Surrogate':'NumericalPatterns Approximate','Pipeline':'Structural','Identification':'Creational Identify'}
    check({(c,m) for c in table for m in table[c]}=={('Mdc'+c,'Pattern'+m) for m,v in expected.items() for c in v.split()+['Starter']},'mapping')
    check(set.union(*(table[k] for k in descend('MdcPatterns')))==table['MdcStarter'],'patterns')
    print('PASS 6 axes, 52 categories, 47 links, 27 memberships, 9 existing patterns')
if __name__=='__main__':
    verify(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else Path(__file__).with_name('MathModelDefCategoryData.xml'))

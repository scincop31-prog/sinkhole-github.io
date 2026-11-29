#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""서울 지반침하 GIS: 공개 지도 수치 검산 + (선택) 전체 점수 CSV 성능 검산.
실행: python verify_map_numbers.py
동일 폴더에 GeoJSON 5개를 놓으면 지도 지표를 재계산함.
원본 학습 데이터 등 전체 모델의 재학습을 수행하는 스크립트는 아닙니다.
"""
from pathlib import Path
from collections import Counter
import csv
import json
import math

ROOT=Path(__file__).resolve().parent
MAP_FILES={
 'A':'step60_google_risk.geojson',
 'F':'model_F_2025_top10.geojson',
 'G':'model_G_2025_top10.geojson',
 'priority':'step60_google_priority.geojson',
 'accident':'step60_google_accident.geojson',
}

def read_geojson(path):
    with path.open(encoding='utf-8') as f:
        obj=json.load(f)
    assert obj.get('type')=='FeatureCollection', f'{path.name}: FeatureCollection이 아님'
    return obj['features']

def write_csv(path, rows, fieldnames):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)

def map_audit():
    missing=[p for p in MAP_FILES.values() if not (ROOT/p).exists()]
    if missing:
        print('지도 GeoJSON 5개가 필요합니다. 없는 파일:',', '.join(missing))
        return
    feats={k:read_geojson(ROOT/p) for k,p in MAP_FILES.items()}
    ids={k:set(str(f['properties']['grid_id']) for f in feats[k]) for k in ('A','F','G')}
    hits=lambda k:sum(int(f['properties'].get('accident_label')==1) for f in feats[k])
    rows=[]
    def add(key,value,calculation):rows.append({'항목':key,'검산값':value,'근거':calculation})
    for k,lab in [('A','모델 A 상위 격자'),('F','모델 F 상위 격자'),('G','모델 G 상위 격자'),('priority','우선조사 후보'),('accident','2025 사고 표시 좌표')]:
        add(lab,len(feats[k]),f'{MAP_FILES[k]} features 개수')
    for k in ('F','G'):
        add(f'{k} 상위격자 내 사고라벨',hits(k),f'{MAP_FILES[k]} accident_label=1 합')
    for a,b in [('A','F'),('A','G'),('F','G')]:
        add(f'{a}·{b} 공통 상위격자',len(ids[a]&ids[b]),'grid_id 교집합')
    out=ROOT/'sinkhole_map_audit.csv';write_csv(out,rows,['항목','검산값','근거'])
    print('\n[지도 데이터 검산]')
    for r in rows: print(f"{r['항목']}: {r['검산값']:,}")
    print('저장:',out)
    print('※ AUC/AP 및 34/36 평가 분모는 상위 10% 지도 파일만으로 검산할 수 없습니다.')

def eval_scores(file,score_col,caption):
    try:
        import pandas as pd
        from sklearn.metrics import roc_auc_score,average_precision_score
        import numpy as np
    except ImportError:
        print('[모델 성능] pandas/numpy/scikit-learn이 필요합니다.');return None
    path=ROOT/file
    if not path.exists():
        print(f'[모델 성능] {file} 없음 — 이 항목 건너뜀');return None
    df=pd.read_csv(path)
    if 'year' in df.columns:df=df[df['year']==2025]
    required=['accident_label',score_col]
    if any(x not in df for x in required):
        print(f'[모델 성능] {file}에 필요 열 {required} 누락');return None
    x=df[required].dropna().reset_index(drop=True)
    if x['accident_label'].nunique()<2: print(f'[모델 성능] {file}에 양/음성 모두 필요');return None
    # 비교 때 사용한 np.argsort(...,kind='stable') 및 상위 10% 반올림 방식
    n=int(math.ceil(len(x)*.10))
    order=np.argsort(-x[score_col].to_numpy(),kind='stable')[:n]
    y=x['accident_label'].astype(int).to_numpy();score=x[score_col].to_numpy()
    return {'모델/실험':caption,'파일':file,'평가 격자':len(x),'사고 양성 격자':int(y.sum()),
      'ROC-AUC':round(float(roc_auc_score(y,score)),6),
      'AP':round(float(average_precision_score(y,score)),8),
      '상위 10% 격자':n,'상위 10% 사고 포착':int(y[order].sum()),
      '비고':'모델별 학습시점·평가범위가 다를 수 있음'}

def scores_audit():
    configs=[
       ('model_step34_2025_scores.csv','score_road_only','A / 기존 전체 격자'),
       ('model_F_2025_scores.csv','score_A','A / F와 동일 평가범위'),
       ('model_F_2025_scores.csv','score_F','F / 2023~2024 학습 지도'),
       ('model_G_2025_scores.csv','score_G','G / 2024 학습 지도'),
    ]
    rows=[r for file,score,name in configs if (r:=eval_scores(file,score,name))]
    if rows:
        out=ROOT/'sinkhole_score_audit.csv';write_csv(out,rows,list(rows[0].keys()))
        print('\n[전체 2025 점수파일 기반 모델 성능 재계산]')
        for r in rows:print(r)
        print('저장:',out)
        print('※ A/F/G 2024년만 학습한 동일조건 비교표는 별도 재학습 코드와 점수 기록이 필요합니다.')

if __name__=='__main__':
    map_audit();scores_audit()

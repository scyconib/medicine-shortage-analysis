"""논문 수치 자동 대조: 01~10 노트북을 모두 실행한 뒤  python code/check_results.py"""
import os, json, numpy as np, pandas as pd, statsmodels.formula.api as smf
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work') + '/'
ok = True
def chk(name, got, want, tol=0.006):
    global ok
    good = abs(got - want) <= tol
    ok &= good
    print(('PASS' if good else 'FAIL'), name, '| 코드', round(float(got), 3), '| 논문', want)

ev_w, ev_all, tb_w, tb_all, mp, stats, win = pd.read_pickle(W + 'res.pkl')
chk('원자료 행', stats['N_RAW'], 774, 0); chk('분석기간 행', stats['N_WIN_ROWS'], 387, 0)
chk('통합 사건', stats['N_EV_W'], 326, 0); chk('성분·제형군', stats['N_KEY_W'], 201, 0)
chk('반복 군', tb_w['반복여부(사건≥2)'].sum(), 57, 0)
Pn = pd.read_pickle(W + 'panel2.pkl')
chk('패널 행', len(Pn), 7216, 0); chk('품목 수', Pn.ITEM_SEQ.nunique(), 3013, 0); chk('보고 건', Pn.보고.sum(), 174, 0)
m = smf.logit('보고 ~ 수입 + h3 + h4 + h6 + h7 + h공급 + 주사 + C(yr)', data=Pn).fit(disp=0, cov_type='cluster', cov_kwds={'groups': Pn.ITEM_SEQ.astype('category').cat.codes})
chk('수입 OR', np.exp(m.params['수입']), 1.63); chk('수입 OR 하한', np.exp(m.conf_int().loc['수입'][0]), 1.14); chk('수입 OR 상한', np.exp(m.conf_int().loc['수입'][1]), 2.32)
s = pd.read_pickle(W + 'mshare.pkl').loc['중인비중']
chk('중·인 비중 OR', s['OR'], 2.58); chk('중·인 OR 하한', s['lo'], 1.08); chk('중·인 OR 상한', s['hi'], 6.19)
T = json.load(open(W + 'top10.json'))
chk('2025 보고 품목', T['n_pos'], 41, 0); chk('위험군 포함', T['hits'], 6, 0); chk('재현율', T['hits'] / T['n_pos'], 0.146)
R = pd.read_pickle(W + 'mlres.pkl'); g = R[(R.특성집합.str.startswith('구조변수'))].set_index('모형')['AUC']
chk('AUC 로지스틱', g['로지스틱(규제)'], 0.60); chk('AUC 랜덤포레스트', g['랜덤포레스트'], 0.61); chk('AUC 부스팅', g['그래디언트부스팅'], 0.65)
w = pd.read_pickle(W + 'reasons2.pkl'); v = w[w.수입.notna()]
chk('원료 수급 국내 %', v[v.수입 == 0]['원료 수급'].mean() * 100, 37.3, 0.06); chk('원료 수급 수입 %', v[v.수입 == 1]['원료 수급'].mean() * 100, 9.1, 0.06)
print('\n전체 결과:', '모두 일치' if ok else '불일치 있음')

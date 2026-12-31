"""Generate the six Week 9 assignment notebooks."""
from pathlib import Path
import nbformat as nbf


HERE = Path(__file__).resolve().parent


def notebook(title, sections):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3"}
    nb.cells = [nbf.v4.new_markdown_cell(f"# {title}")]
    for kind, text in sections:
        nb.cells.append(
            nbf.v4.new_markdown_cell(text) if kind == "md"
            else nbf.v4.new_code_cell(text)
        )
    return nb


A = [
("md", "## A1-A3 · Audit the design matrix before fitting"),
("code", """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import reglib
import edalib
import vizlib

DATA = Path("data")
cc = pd.read_csv(DATA / "clinic_costs.csv")
measured = ["age_years", "bmi", "severity_index", "chronic_conditions",
            "visits_year", "days_inpatient", "distance_km", "insured",
            "income_household_pkr"]
SEED = 9
print("shape:", cc.shape, "seed:", SEED)
"""),
("code", """def audit_design(X, names):
    X = np.asarray(X, float)
    n, p = X.shape
    sv = np.linalg.svd(X, compute_uv=False)
    rank = int(np.linalg.matrix_rank(X))
    cond_x = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
    cond_xtx = cond_x ** 2 if np.isfinite(cond_x) else np.inf
    constant = [names[j] for j in range(p)
                if np.nanmax(X[:, j]) == np.nanmin(X[:, j])]
    nan_cols = [names[j] for j in range(p) if np.isnan(X[:, j]).any()]
    return {"n": n, "p": p, "rank": rank, "rank_deficiency": p-rank,
            "cond_X": cond_x, "cond_XtX": cond_xtx,
            "digits_lost": np.log10(cond_x) if np.isfinite(cond_x) else np.inf,
            "constant": constant, "nan_columns": nan_cols}

X1, names1 = reglib.design_matrix(
    cc, measured, ["region"], intercept=True, drop_first=True)
X2, names2 = reglib.design_matrix(
    cc, measured, ["region"], intercept=True, drop_first=False)
components = ["cost_outpatient_pkr", "cost_inpatient_pkr", "cost_pharmacy_pkr"]
X3, names3 = reglib.design_matrix(cc, components, [], intercept=True)

for label, X, names in [(\"honest\", X1, names1),
                        ("all four dummies\", X2, names2),
                        ("components", X3, names3)]:
    print("\\n" + label)
    print(audit_design(X, names))
print("\\ndependent set:")
print("intercept - region=East - region=North - region=South - region=West = 0")
print("SVD dependent sets:", reglib.dependent_sets(X2, names2))
"""),
("md", "### A2 · The dummy trap and direct inverse"),
("code", """gram = X2.T @ X2
try:
    gram_inverse = np.linalg.inv(gram)
    print("inv(X.T X) returned; max |entry| =", np.max(np.abs(gram_inverse)))
    print("is finite:", np.isfinite(gram_inverse).all())
except np.linalg.LinAlgError as exc:
    print("unexpected exception:", exc)

print("Pairwise twin-column report:",
      edalib.twin_columns(cc, measured + ["region"]))
"""),
("md", "### A3 · Component identity and scale spread"),
("code", """y_cost = cc["annual_cost_pkr"].to_numpy(float)
beta_components = np.linalg.solve(X3.T @ X3, X3.T @ y_cost)
print("component beta:", beta_components)
print("component R2:", reglib.check if False else
      1 - np.sum((y_cost-X3@beta_components)**2)/np.sum((y_cost-y_cost.mean())**2))
print("sums equal target:",
      np.array_equal(cc[components].sum(axis=1).to_numpy(), y_cost.astype(int)))

income_sd = cc["income_household_pkr"].to_numpy().std(ddof=1)
bmi_sd = cc["bmi"].to_numpy().std(ddof=1)
print(f"sd(income)={income_sd:.2f}")
print(f"sd(bmi)={bmi_sd:.4f}")
print(f"ratio={income_sd/bmi_sd:.0f}x")
"""),
("md", """**Rule for all scripts:** A column that is part of or mathematically derived
from the target must not enter `X`.  A column derived from other predictors
can create exact or near dependence and must also be excluded from both fit
and interpretation.  A column recorded after the target is unavailable at
prediction time and must be treated as leakage, even if it is highly
predictive."""
),
]

B = [
("md", "## B1-B6 · Linear regression written from NumPy"),
("code", """import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import mylib, reglib, vizlib

DATA = Path("data")
cc = pd.read_csv(DATA / "clinic_costs.csv")
"""),
("md", "### B1 · Hand-arithmetic file"),
("code", """six = pd.read_csv(DATA / "ols_six.csv")
X6 = np.column_stack([np.ones(6),
                      six["x1_staff_delta"].to_numpy(float),
                      six["x2_shift_delta"].to_numpy(float)])
y6 = six["y_throughput"].to_numpy(float)
beta6 = mylib.ols_qr(X6, y6)
e6 = y6 - X6 @ beta6
sse6 = e6 @ e6
sst6 = np.sum((y6-y6.mean())**2)
ssr6 = np.sum((X6@beta6-y6.mean())**2)
sigma26 = sse6/(len(y6)-X6.shape[1])
se6 = np.sqrt(sigma26*np.diag(np.linalg.inv(X6.T@X6)))
print("XTX=", X6.T@X6)
print("XTy=", X6.T@y6)
print("beta=", beta6)
print("residuals=", e6)
print("normal equations=", X6.T@e6)
print("SSE/SST/SSR=", sse6, sst6, ssr6)
print("R2=", ssr6/sst6)
print("sigma2/sigma=", sigma26, np.sqrt(sigma26))
print("se/t=", se6, beta6/se6)

five = pd.read_csv(DATA / "ols_five.csv")
X5 = np.column_stack([np.ones(5), five["hours_studied"].to_numpy(float)])
y5 = five["exam_score"].to_numpy(float)
beta5 = mylib.ols_qr(X5, y5)
yhat5 = X5 @ beta5
print("ols_five beta/R2/RMSE/MAE:",
      beta5, mylib.r2(y5,yhat5), mylib.rmse(y5,yhat5), mylib.mae(y5,yhat5))
"""),
("md", "### B2 · Five solvers on the honest matrix"),
("code", """measured = ["age_years","bmi","severity_index","chronic_conditions",
            "visits_year","days_inpatient","distance_km","insured",
            "income_household_pkr"]
X1, names1 = reglib.design_matrix(cc, measured, ["region"],
                                  intercept=True, drop_first=True)
y = cc["annual_cost_pkr"].to_numpy(float)
solvers = [
    ("inv", mylib.ols_inv), ("solve", mylib.ols_solve),
    ("cholesky", mylib.ols_cholesky), ("qr", mylib.ols_qr),
    ("svd/pinv", mylib.ols_svd)]
solutions = {}
timings = {}
for label, fn in solvers:
    start = time.perf_counter()
    beta = fn(X1, y)
    timings[label] = time.perf_counter()-start
    solutions[label] = beta
table = reglib.solver_table(solutions, names1, reference="qr")
print(table)
print("\\nagreement matrix")
print(reglib.agreement_matrix(solutions))
print("\\ntiming seconds", timings)
print("beta severity/visits/insured:",
      table.loc["severity_index","qr"], table.loc["visits_year","qr"],
      table.loc["insured","qr"])
"""),
("md", "### B3 · The singular matrix"),
("code", """X2, names2 = reglib.design_matrix(cc, measured, ["region"],
                                  intercept=True, drop_first=False)
singular = {}
timings2 = {}
for label, fn in solvers:
    start = time.perf_counter()
    beta = fn(X2, y)
    timings2[label] = time.perf_counter()-start
    singular[label] = beta
    yhat = X2 @ beta
    print(label, "max|beta|=", np.max(np.abs(beta)),
          "R2=", mylib.r2(y, yhat))
print("fixed matrix X1: intercept + k-1 dummies, rank",
      np.linalg.matrix_rank(X1))
"""),
("md", "### B4 · Gradient descent, raw and standardized"),
("code", """target = mylib.r2 if False else float(np.sum((y-X1@mylib.ols_qr(X1,y))**2))
beta_qr = mylib.ols_qr(X1, y)
j_qr = np.sum((y-X1@beta_qr)**2)/(2*len(y))
print("exact J =", repr(j_qr))

histories = {}
raw_summary = []
for eta in [0.1, 1e-6, 1e-12, 1e-14]:
    beta, history, niter, status = mylib.linear_gd(X1, y, eta, max_iter=20000)
    jfinal = history[-1] if np.isfinite(history[-1]) else float("inf")
    raw_summary.append((eta, status, jfinal, np.max(np.abs(beta-beta_qr))))
    histories[f"raw eta={eta:g}"] = history
print("raw GD summary")
for row in raw_summary:
    print(row)

Xs, mu, sd = reglib.standardise(X1)
beta_std, history_std, niter_std, status_std = mylib.linear_gd(
    Xs, y, eta=0.5, max_iter=20000, tol=1e-12)
beta_back = np.empty_like(beta_std)
beta_back[0] = beta_std[0] - np.sum(beta_std[1:] * mu[1:] / sd[1:])
beta_back[1:] = beta_std[1:] / sd[1:]
j_std = np.sum((y-Xs@beta_std)**2)/(2*len(y))
print("standardized:", status_std, niter_std, j_std)
print("max backtransform difference:", np.max(np.abs(beta_back-beta_qr)))

fig, ax = plt.subplots(figsize=(8.2,5.2))
reglib.convergence_plot(ax, histories, target=j_qr)
reglib.convergence_plot(ax, {"standardized eta=0.5": history_std},
                       target=j_qr)
ax.set_title("Linear gradient descent: raw vs standardized", loc="left")
vizlib.save_fig(fig, "partB_convergence.png",
                note="Week 9 Task B4; target J from NumPy QR")
plt.show()
"""),
("md", "### B5 · Two-parameter descent path"),
("code", """X2path = np.column_stack([np.ones(len(cc)), cc["visits_year"].to_numpy(float)])
y2 = cc["annual_cost_pkr"].to_numpy(float)
beta2 = mylib.ols_qr(X2path, y2)
beta_path, h2, n2, s2 = mylib.linear_gd(X2path, y2, eta=0.1, max_iter=2000,
                                       beta0=np.array([7000.0, 500.0]))
cost_fn = lambda b0,b1: np.sum((y2-(b0+b1*cc["visits_year"].to_numpy(float)))**2)/(2*len(y2))
X2s,mu2,sd2=reglib.standardise(X2path)
bp=np.zeros(X2s.shape[1])
walk=[np.array([bp[0]-bp[1]*mu2[1]/sd2[1],bp[1]/sd2[1]])]
for _ in range(100):
    residual=y2-X2s@bp
    grad=-X2s.T@residual/len(y2)
    bp=bp-.5*grad
    walk.append(np.array([bp[0]-bp[1]*mu2[1]/sd2[1],bp[1]/sd2[1]]))
fig, ax = plt.subplots(figsize=(8.2,5.2))
reglib.descent_path_plot(
    ax, walk, cost_fn, (beta2[0]-10000, beta2[0]+10000),
    (beta2[1]-1500, beta2[1]+1500), optimum=beta2)
# Add the actual walk from gradient descent if it was captured.
ax.set_title("Linear cost surface: intercept and visits", loc="left")
vizlib.save_fig(fig, "partB_path.png",
                note="Week 9 Task B5; exact solution from NumPy QR")
plt.show()
"""),
("md", "### B6 · scikit-learn oracle, comparison only"),
("code", """from sklearn.linear_model import LinearRegression
oracle = LinearRegression(fit_intercept=False).fit(X1, y)
agreement = np.max(np.abs(oracle.coef_-mylib.ols_qr(X1,y)))
print("max|sklearn-our QR| =", agreement)
"""),
]

C = [
("md", "## C1-C4 · Evaluate and interpret the cost model"),
("code", """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import mylib, reglib, vizlib

DATA = Path("data")
cc = pd.read_csv(DATA/"clinic_costs.csv")
SEED=9
perm=np.random.default_rng(SEED).permutation(len(cc))
n_train=int(0.70*len(cc))
train,test=cc.iloc[perm[:n_train]],cc.iloc[perm[n_train:]]
print("split:", len(train), len(test))
"""),
("md", "### C1 · Six metrics on the hand file"),
("code", """five=pd.read_csv(DATA/"ols_five.csv")
X5=np.column_stack([np.ones(5),five["hours_studied"].to_numpy(float)])
y5=five["exam_score"].to_numpy(float)
beta5=mylib.ols_qr(X5,y5)
yhat5=X5@beta5
print("R2",mylib.r2(y5,yhat5))
print("adj R2",mylib.adj_r2(y5,yhat5,X5.shape[1]))
print("RMSE",mylib.rmse(y5,yhat5))
print("MAE",mylib.mae(y5,yhat5))
print("MAPE",mylib.mape(y5,yhat5))
print("residual SE",mylib.residual_se(y5,yhat5,X5.shape[1]))
"""),
("md", "### C2 · Memo model versus honest model"),
("code", """measured=["age_years","bmi","severity_index","chronic_conditions","visits_year",
          "days_inpatient","distance_km","insured","income_household_pkr"]
ytr=train["annual_cost_pkr"].to_numpy(float)
yte=test["annual_cost_pkr"].to_numpy(float)

Xmtr,nmh=reglib.design_matrix(train,measured,["region"],True,True)
Xmte,nmh=reglib.design_matrix(test,measured,["region"],True,True)
betah=mylib.ols_qr(Xmtr,ytr)
fittr=Xmtr@betah
fitte=Xmte@betah
print("honest train/test R2:",
      mylib.r2(ytr,fittr),mylib.r2(yte,fitte))
print("honest adj R2/test RMSE/MAE:",
      mylib.adj_r2(ytr,fittr,Xmtr.shape[1]),mylib.rmse(yte,fitte),mylib.mae(yte,fitte))

Xmtr_leak,nml=reglib.design_matrix(
    train, measured+["cost_outpatient_pkr"], ["region"], True, True)
Xmte_leak,nml=reglib.design_matrix(
    test, measured+["cost_outpatient_pkr"], ["region"], True, True)
betal=mylib.ols_qr(Xmtr_leak,ytr)
fittr=Xmtr_leak@betal
fitte=Xmte_leak@betal
print("memo train/test R2:",
      mylib.r2(ytr,fittr),mylib.r2(yte,fitte))
print("memo adj R2/test RMSE:",
      mylib.adj_r2(ytr,fittr,Xmtr_leak.shape[1]),mylib.rmse(yte,fitte))
print("target sd:", cc["annual_cost_pkr"].to_numpy(float).std(ddof=1))

Xnoise,nrn=reglib.design_matrix(cc,measured,["region"],True,True)
yn=cc["annual_cost_pkr"].to_numpy(float)
betan=mylib.ols_qr(Xnoise,yn)
noise_rng=np.random.default_rng(1234)
for k in range(6):
    if k>0:
        Xnoise=np.column_stack([Xnoise,noise_rng.normal(size=len(cc))])
    betan=mylib.ols_svd(Xnoise,yn)
    yhn=Xnoise@betan
    print(k, mylib.r2(yn,yhn), mylib.adj_r2(yn,yhn,Xnoise.shape[1]))
"""),
("md", "### C3 · Sign flip, severity bands, and deciles"),
("code", """vis=cc["visits_year"].to_numpy(float)
cost=cc["annual_cost_pkr"].to_numpy(float)
sev=cc["severity_index"].to_numpy(float)
Xsimple=np.column_stack([np.ones(len(cc)),vis])
Xmulti=np.column_stack([np.ones(len(cc)),vis,sev])
bs=mylib.ols_qr(Xsimple,cost)
bm=mylib.ols_qr(Xmulti,cost)
print("simple/multiple coefficients:",bs,bm)
print("simple/multiple R2:",
      mylib.r2(cost,Xsimple@bs),mylib.r2(cost,Xmulti@bm))
print("correlation:",np.corrcoef(vis,sev)[0,1])

rows=[]
for lo in range(1,10):
    mask=(sev>=lo)&(sev<lo+1)
    if lo==9:
        mask=(sev>=9)&(sev<=10)
    if mask.sum():
        Xb=np.column_stack([np.ones(mask.sum()),vis[mask]])
        bb=mylib.ols_qr(Xb,cost[mask])
        rows.append((f"{lo}-{lo+1}",mask.sum(),bb[1]))
print("width bands:",rows)

cc2=cc.assign(severity_decile=pd.qcut(cc["severity_index"],10,duplicates="drop"))
decile=[]
for _,grp in cc2.groupby("severity_decile",observed=True):
    Xd=np.column_stack([np.ones(len(grp)),grp["visits_year"].to_numpy(float)])
    yd=grp["annual_cost_pkr"].to_numpy(float)
    decile.append(mylib.ols_qr(Xd,yd)[1])
print("decile visit slopes:",decile)

fig,axes=plt.subplots(1,2,figsize=(12,5))
axes[0].scatter(vis,cost,s=12,alpha=.35)
axes[0].plot(vis,Xsimple@bs,lw=2,label="pooled slope")
axes[0].set_xlabel("clinic visits per year");axes[0].set_ylabel("annual cost (PKR)")
axes[0].legend(frameon=False)
colors=plt.cm.tab10(np.linspace(0,1,9))
bands=np.floor(sev).clip(1,9).astype(int)
axes[1].scatter(vis,cost,c=bands,cmap="tab10",s=12,alpha=.35)
for lo,c in zip(range(1,10),colors):
    mask=(bands==lo)
    if mask.sum():
        Xb=np.column_stack([np.ones(mask.sum()),vis[mask]])
        bb=mylib.ols_qr(Xb,cost[mask])
        xline=np.linspace(vis[mask].min(),vis[mask].max(),30)
        axes[1].plot(xline,bb[0]+bb[1]*xline,c=c,lw=1.5)
axes[1].set_xlabel("clinic visits per year");axes[1].set_ylabel("annual cost (PKR)")
fig.suptitle("The sign flip: pooled versus severity-fixed lines",x=.02,ha="left")
vizlib.save_fig(fig,"partC_signflip.png",
                note="Week 9 Task C3; pooled and within equal-width severity bands")
plt.show()
"""),
("md", "### C4 · Residual panel and coefficient table"),
("code", """Xmtr,names=reglib.design_matrix(train,measured,["region"],True,True)
betah=mylib.ols_qr(Xmtr,ytr)
yhatr=Xmtr@betah
e=ytr-yhatr
sigma2=(e@e)/(len(ytr)-Xmtr.shape[1])
cov=sigma2*np.linalg.inv(Xmtr.T@Xmtr)
se=np.sqrt(np.diag(cov))
coef=reglib.coef_table(names,betah,se)
print(coef)

fig,axes=plt.subplots(2,2,figsize=(12,9))
reglib.residual_panel(axes.ravel(),ytr,yhatr)
fig.suptitle("Honest model residual diagnostics (979-row training fit)",x=.02,ha="left")
vizlib.save_fig(fig,"partC_residuals.png",
                note="Week 9 Task C4; honest measured-predictor model")
plt.show()
"""),
]

D = [
("md", "## D1-D5 · Logistic regression built twice"),
("code", """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import mylib, reglib, vizlib

DATA=Path("data")
"""),
("md", "### D1 · Hand step and perfect separation"),
("code", """four=pd.read_csv(DATA/"logit_four.csv")
X4=np.column_stack([np.ones(4),four["hours_studied"].to_numpy(float)])
y4=four["passed"].to_numpy(float)
p4=mylib.sigmoid(X4@np.zeros(2))
print("p at zero=",p4)
print("J at zero=",mylib.logistic_loss(X4,y4,np.zeros(2)))
print("grad b/w=",X4.T@(p4-y4)/len(y4))
beta4=np.array([0.0,0.5])
p4step=mylib.sigmoid(X4@beta4)
print("after step p=",p4step)
print("after step J=",mylib.logistic_loss(X4,y4,beta4))

weights={}
for max_iter in [10,100,1000,40]:
    beta,history,niter=mylib.irls_logistic(X4,y4,max_iter=max_iter,tol=1e-14)
    weights[max_iter]=(beta,mylib.logistic_loss(X4,y4,beta),
                       -beta[0]/beta[1])
print("separable weights:",weights)
"""),
("md", "### D2 · Screening gradient descent"),
("code", """screen=pd.read_csv(DATA/"screening_outcomes.csv")
SEED=9
perm=np.random.default_rng(SEED).permutation(len(screen))
n_train=int(.70*len(screen))
train,test=screen.iloc[perm[:n_train]],screen.iloc[perm[n_train:]]
features=["age_years","bmi","glucose_mgdl","sbp_mmhg","family_history",
          "smoker","activity_hrs_week"]
Xtr,names=reglib.design_matrix(train,features,["sex"],True,True)
Xte,names=reglib.design_matrix(test,features,["sex"],True,True)
ytr=train["diagnosis"].to_numpy(float)
"""
),
("code", """raw_histories={}
raw_summaries={}
for eta in [0.1,1e-4,1e-6]:
    beta,h,n,s=mylib.logistic_gd(Xtr,ytr,eta,max_iter=30000,tol=1e-8)
    raw_histories[f"raw eta={eta:g}"]=h
    raw_summaries[eta]=(h[-1],n,s,beta)
print("raw logistic GD:",raw_summaries)

Xs,mu,sd=reglib.standardise(Xtr)
beta_gd,h,n,s=mylib.logistic_gd(Xs,ytr,eta=.5,max_iter=30000,tol=8.2e-11)
print("standardized steps/loss/status:",n,h[-1],s)

beta_irls,hh,ni=mylib.irls_logistic(Xtr,ytr,max_iter=100,tol=1e-10)
print("IRLS iterations/loss:",ni+1,hh[-1])
beta_back=np.empty_like(beta_gd)
beta_back[0]=beta_gd[0]-np.sum(beta_gd[1:]*mu[1:]/sd[1:])
beta_back[1:]=beta_gd[1:]/sd[1:]
print("max GD backtransform vs IRLS:",np.max(np.abs(beta_back-beta_irls)))

fig,ax=plt.subplots(figsize=(8.2,5.2))
reglib.convergence_plot(ax,raw_histories,target=0.28036271)
reglib.convergence_plot(ax,{"standardized eta=0.5":h},target=.28036271)
ax.set_title("Logistic gradient descent convergence",loc="left")
vizlib.save_fig(fig,"partD_convergence.png",
                note="Week 9 Task D2; target train log-loss from IRLS")
plt.show()
"""),
("md", "### D3-D4 · IRLS coefficients and odds ratios"),
("code", """beta,history,niter=mylib.irls_logistic(Xtr,ytr,max_iter=100,tol=1e-10)
coef=pd.DataFrame({"beta":beta,"odds_ratio":np.exp(beta)},index=names)
print(coef)
print("iterations=",niter,"train log-loss=",history[-1])
print("key coefficients:",
      dict(zip(names,beta)))

odds=np.exp(beta[names.index("family_history")])
print("odds ratio family history=",odds)
for base_p in [.05,.40]:
    base_odds=base_p/(1-base_p)
    new_p=(base_odds*odds)/(1+base_odds*odds)
    print(base_p,"->",new_p)
"""),
("md", "### D5 · scikit-learn oracle"),
("code", """from sklearn.linear_model import LogisticRegression
oracle=LogisticRegression(fit_intercept=False,C=1e12,max_iter=5000,tol=1e-10)
oracle.fit(Xtr,ytr)
agreement=np.max(np.abs(oracle.coef_[0]-beta))
print("max|sklearn-IRLS|=",agreement)
"""),
]

E = [
("md", "## E1-E3 · The honest classification number"),
("code", """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import mylib, reglib, vizlib
DATA=Path("data")

screen=pd.read_csv(DATA/"screening_outcomes.csv")
SEED=9
perm=np.random.default_rng(SEED).permutation(len(screen))
n_train=int(.70*len(screen))
train,test=screen.iloc[perm[:n_train]],screen.iloc[perm[n_train:]]
features=["age_years","bmi","glucose_mgdl","sbp_mmhg","family_history",
          "smoker","activity_hrs_week"]
Xtr,names=reglib.design_matrix(train,features,["sex"],True,True)
Xte,names=reglib.design_matrix(test,features,["sex"],True,True)
ytr=train["diagnosis"].to_numpy(float)
yte=test["diagnosis"].to_numpy(float)
beta,history,niter=mylib.irls_logistic(Xtr,ytr,max_iter=100,tol=1e-10)
prob=mylib.sigmoid(Xte@beta)
print("split",len(train),len(test),"prevalence",yte.mean())
"""),
("md", "### E1 · Metrics and baseline"),
("code", """tp,fn,fp,tn=mylib.confusion(yte,prob,.50)
print("confusion tp/fn/fp/tn:",tp,fn,fp,tn)
print("accuracy/precision/recall/specificity/F1:",
      mylib.accuracy(tp,fn,fp,tn),mylib.precision(tp,fn,fp,tn),
      mylib.recall(tp,fn,fp,tn),mylib.specificity(tp,fn,fp,tn),
      mylib.f1(tp,fn,fp,tn))
print("do-nothing accuracy:",(yte==0).mean())

fig,ax=plt.subplots(figsize=(7,5))
reglib.confusion_plot(ax,tp,fn,fp,tn)
ax.set_title("Test confusion matrix at threshold 0.50",loc="left")
vizlib.save_fig(fig,"partE_confusion.png",
                note="Week 9 Task E1; textbook orientation, actual-positive top")
plt.show()
"""),
("md", "### E2 · Hand ten-case AUC and all-720 AUC"),
("code", """hand=pd.DataFrame({
    "y":[0,1,1,1,0,1,0,0,1,0],
    "p":[.600578,.557679,.212158,.123537,.114367,.074773,.061313,.032861,.016037,.004317]
}).sort_values("p",ascending=False)
positive=hand.loc[hand.y==1,"p"].to_numpy()
negative=hand.loc[hand.y==0,"p"].to_numpy()
concordant=np.sum(positive[:,None]>negative[None,:])
ties=np.sum(positive[:,None]==negative[None,:])
print("hand concordant/ties/AUC:",concordant,ties,(concordant+.5*ties)/25)

thresholds,fpr,tpr=mylib.roc_sweep(yte,prob)
auc_trap=mylib.auc_trapezoid(fpr,tpr)
auc_pairs=mylib.auc_pairs(yte,prob)
print("distinct thresholds",len(thresholds))
print("AUC trapezoid/pairs:",auc_trap,auc_pairs)
from sklearn.metrics import roc_auc_score
print("AUC sklearn:",roc_auc_score(yte,prob))

fig,ax=plt.subplots(figsize=(7,5))
reglib.roc_plot(ax,fpr,tpr,auc_trap)
ax.set_title("Test ROC curve",loc="left")
vizlib.save_fig(fig,"partE_roc.png",
                note="Week 9 Task E2; ROC and AUC from NumPy")
plt.show()

precision=[]
recall=[]
for t in np.unique(np.r_[0.0,prob])[::-1]:
    tp,fn,fp,tn=mylib.confusion(yte,prob,float(t))
    precision.append(mylib.precision(tp,fn,fp,tn))
    recall.append(mylib.recall(tp,fn,fp,tn))
fig,ax=plt.subplots(figsize=(7,5))
reglib.pr_plot(ax,recall,precision,baseline=yte.mean())
ax.set_title("Test precision-recall curve",loc="left")
vizlib.save_fig(fig,"partE_pr.png",
                note="Week 9 Task E2; prevalence baseline, not 0.5")
plt.show()

fig,ax=plt.subplots(figsize=(7,5))
cal=reglib.calibration_plot(ax,prob,yte,bins=10)
ax.set_title("Test calibration curve",loc="left")
vizlib.save_fig(fig,"partE_calibration.png",
                note="Week 9 Task E2; equal-count probability bins")
plt.show()
"""),
("md", "### E3 · Cost threshold and leaked column"),
("code", """thresholds=np.unique(np.r_[0.0,prob])[::-1]
curves={k:[] for k in ["precision","recall","F1","accuracy","cost"]}
rows=[]
for t in thresholds:
    tp,fn,fp,tn=mylib.confusion(yte,prob,float(t))
    pr=mylib.precision(tp,fn,fp,tn)
    rc=mylib.recall(tp,fn,fp,tn)
    f1=mylib.f1(tp,fn,fp,tn)
    ac=mylib.accuracy(tp,fn,fp,tn)
    cost=fp*4000+fn*180000
    rows.append((float(t),tp,fn,fp,tn,pr,rc,f1,ac,cost))
    curves["precision"].append(pr);curves["recall"].append(rc)
    curves["F1"].append(f1);curves["accuracy"].append(ac)
    curves["cost"].append(cost)

table=pd.DataFrame(rows,columns=["threshold","TP","FN","FP","TN","precision",
                                 "recall","F1","accuracy","cost_pkr"])
print(table.nsmallest(10,"cost_pkr").to_string(index=False))
best_f1=table.loc[table["F1"].idxmax()]
print("best F1:",best_f1.to_dict())
chosen=table.loc[table["cost_pkr"].idxmin(),"threshold"]
print("minimum-cost threshold:",chosen)

fixed_thresholds=[.05,.10,.15,.20,.30,.50,.70,.90]
fixed_rows=[]
for t in fixed_thresholds:
    tp,fn,fp,tn=mylib.confusion(yte,prob,t)
    fixed_rows.append((t,tp,fn,fp,tn,mylib.precision(tp,fn,fp,tn),
                       mylib.recall(tp,fn,fp,tn),mylib.f1(tp,fn,fp,tn),
                       mylib.accuracy(tp,fn,fp,tn),
                       fp*4000+fn*180000))
fixed=pd.DataFrame(fixed_rows,columns=["t","TP","FN","FP","TN","precision",
                                       "recall","F1","accuracy","cost_pkr"])
print("fixed cost table:")
print(fixed.to_string(index=False))
chosen=fixed.loc[fixed["cost_pkr"].idxmin(),"t"]
print("cost-chosen threshold:",chosen)

fig,ax=plt.subplots(figsize=(8.2,5.2))
reglib.threshold_plot(ax,thresholds,
                      {k:curves[k] for k in ["precision","recall","F1","accuracy"]},
                      chosen=chosen)
ax.set_title("Classification threshold sweep",loc="left")
vizlib.save_fig(fig,"partE_threshold.png",
                note="Week 9 Task E3; cost-chosen threshold marked")
plt.show()

# Refit honestly and then add the post-outcome column for a direct price.
Xleaktr,names_leak=reglib.design_matrix(
    train,features+["meds_dispensed"],["sex"],True,True)
Xleakte,names_leak=reglib.design_matrix(
    test,features+["meds_dispensed"],["sex"],True,True)
beta_leak,_,_=mylib.irls_logistic(Xleaktr,ytr,max_iter=100,tol=1e-10)
prob_leak=mylib.sigmoid(Xleakte@beta_leak)
tp,fn,fp,tn=mylib.confusion(yte,prob_leak,.50)
print("leaked 0.50 accuracy/F1:",
      mylib.accuracy(tp,fn,fp,tn),mylib.f1(tp,fn,fp,tn))
from sklearn.metrics import roc_auc_score
print("honest/leak AUC:",roc_auc_score(yte,prob),roc_auc_score(yte,prob_leak))
idx=names_leak.index("meds_dispensed")
print("leak beta/odds ratio:",beta_leak[idx],np.exp(beta_leak[idx]))
"""),
]

F = [
("md", "## Task F · Bonus: ridge regression on the singular matrix"),
("code", """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import mylib, reglib, vizlib

cc=pd.read_csv(Path("data")/"clinic_costs.csv")
measured=["age_years","bmi","severity_index","chronic_conditions","visits_year",
          "days_inpatient","distance_km","insured","income_household_pkr"]
X,names=reglib.design_matrix(cc,measured,["region"],True,False)
y=cc["annual_cost_pkr"].to_numpy(float)
pinv=mylib.ols_svd(X,y)

def ridge_fit(X,y,lam):
    return np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@y)

lambdas=np.logspace(-8,6,29)
betas=np.vstack([ridge_fit(X,y,lam) for lam in lambdas])
print("p/rank:",X.shape,np.linalg.matrix_rank(X))
print("pinv max|beta|:",np.max(np.abs(pinv)))
print("smallest/largest ridge lambda max|beta|:",
      np.max(np.abs(betas[0])),np.max(np.abs(betas[-1])))

fig,ax=plt.subplots(figsize=(9,5.5))
for j,name in enumerate(names):
    ax.plot(lambdas,betas[:,j],lw=1.5,label=name)
ax.set_xscale("log")
ax.set_xlabel("lambda")
ax.set_ylabel("ridge coefficient")
ax.legend(frameon=False,ncol=2,fontsize=8)
ax.set_title("Ridge coefficients on the rank-deficient matrix",loc="left")
vizlib.save_fig(fig,"partF_ridge_path.png",
                note="Week 9 Task F; ridge with lambda on all coefficients")
plt.show()

# Five-fold cross-validation using the published seed.
rng=np.random.default_rng(9)
fold=np.array_split(rng.permutation(len(X)),5)
cv=[]
for lam in lambdas:
    mse=[]
    for i in range(5):
        va=fold[i]
        tr=np.setdiff1d(np.arange(len(X)),va)
        b=ridge_fit(X[tr],y[tr],lam)
        mse.append(np.mean((y[va]-X[va]@b)**2))
    cv.append(np.mean(mse))
lam_cv=lambdas[np.argmin(cv)]
print("CV lambda and RMSE:",lam_cv,np.sqrt(np.min(cv)))
print("ridge at CV max|beta|:",
      np.max(np.abs(ridge_fit(X,y,lam_cv))))
"""),
]


def main():
    specs = [
        ("TaskA.ipynb", "Week 9 — Task A: Design Matrix", A),
        ("TaskB.ipynb", "Week 9 — Task B: Linear Regression", B),
        ("TaskC.ipynb", "Week 9 — Task C: Cost Model Evaluation", C),
        ("TaskD.ipynb", "Week 9 — Task D: Logistic Regression", D),
        ("TaskE.ipynb", "Week 9 — Task E: Honest Classification", E),
        ("TaskF.ipynb", "Week 9 — Task F: Ridge Bonus", F),
    ]
    for filename, title, sections in specs:
        nb = notebook(title, sections)
        path = HERE / filename
        nbf.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    main()

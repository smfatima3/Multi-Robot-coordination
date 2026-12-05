"""Convex regression and certified finite-domain resource allocation.
No simulator dependencies; see CALIBRATION_PROOFS.md for exact assumptions.
"""
import numpy as np
from scipy.optimize import linprog


def fit_convex(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);n=len(x)
    if n<3 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x)<=0) or x[0]<=0:
        raise ValueError('Invalid positive increasing calibration knots')
    A=[];B=[]
    for i in range(n):
        row=np.zeros(2*n);row[i]=1;row[n+i]=-1;A.append(row);B.append(y[i])
        row=np.zeros(2*n);row[i]=-1;row[n+i]=-1;A.append(row);B.append(-y[i])
    for i in range(n-1):
        row=np.zeros(2*n);row[i+1]=1;row[i]=-1;A.append(row);B.append(0)
    for i in range(n-2):
        h=x[i+1]-x[i];j=x[i+2]-x[i+1]
        row=np.zeros(2*n);row[i]=-1/h;row[i+1]=1/h+1/j;row[i+2]=-1/j;A.append(row);B.append(0)
    res=linprog(np.r_[np.zeros(n),np.ones(n)],A_ub=A,b_ub=B,bounds=[(0,None)]*(2*n),method='highs')
    if not res.success:raise RuntimeError(res.message)
    v=res.x[:n];slopes=np.diff(v)/np.diff(x)
    if np.max(slopes)>1e-6 or np.min(np.diff(slopes)) < -1e-6:raise RuntimeError('Convexity verification failed')
    return {'x':x.tolist(),'y':v.tolist()}


def predict(model,rho):
    x=np.asarray(model['x']);y=np.asarray(model['y'])
    if rho<x[0]-1e-10 or rho>x[-1]+1e-10:raise ValueError('Extrapolation prohibited')
    return float(np.interp(rho,x,y))


def allocate(models,R,minimum_fraction=0.0,maximum_fraction=1.0):
    names=list(models);n=len(names);A=[];B=[];bounds=[]
    for k,name in enumerate(names):
        x=np.asarray(models[name]['x']);y=np.asarray(models[name]['y']);bounds.append((max(x[0],minimum_fraction*R),min(x[-1],maximum_fraction*R)))
        for i,slope in enumerate(np.diff(y)/np.diff(x)):
            row=np.zeros(2*n);row[k]=slope;row[n+k]=-1
            A.append(row);B.append(slope*x[i]-y[i])
    bounds += [(None,None)]*n
    eq=np.r_[np.ones(n),np.zeros(n)][None,:]
    res=linprog(np.r_[np.zeros(n),np.ones(n)],A_ub=A,b_ub=B,A_eq=eq,b_eq=[R],bounds=bounds,method='highs')
    if not res.success:raise RuntimeError('Allocation infeasible or solver failure: '+res.message)
    objective=sum(predict(models[name],res.x[k]) for k,name in enumerate(names))
    dual=float(np.dot(B,res.ineqlin.marginals)+R*res.eqlin.marginals[0])
    for i,(lo,hi) in enumerate(bounds):
        if lo is not None:dual+=lo*res.lower.marginals[i]
        if hi is not None:dual+=hi*res.upper.marginals[i]
    if not np.isclose(res.x[:n].sum(),R,rtol=1e-8) or not np.isclose(objective,dual,rtol=1e-7,atol=1e-7):
        raise RuntimeError('Primal-dual certificate failed')
    return {name:float(res.x[k]/R) for k,name in enumerate(names)}, {'primal':objective,'dual':dual,'gap':abs(objective-dual)}

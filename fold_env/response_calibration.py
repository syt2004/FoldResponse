"""Short held-fold response calibration, used only to rank training branches."""
import numpy as np


def features(outcome,commands,predicted):
    # No candidate identity. The same local displacement has different effects
    # at the beginning of the turn versus pressing near the support.
    delta=commands[:,-1,[41,45,49]]-commands[0,-1,[41,45,49]]
    direct=delta/.015
    q=outcome.current[[41,45,49]]
    context=np.array([1.,q[0]*4,q[1]*4,outcome.start*3])
    dscore=np.clip(predicted-predicted[0],-6.,6.)[:,None]/2
    source=np.concatenate([dscore,direct],1)
    return (source[:,:,None]*context[None,None]).reshape(len(commands),-1)


def calibrated_scores(outcome,commands,predicted,calibration):
    if not outcome.held or outcome.release:
        return predicted
    x=features(outcome,commands,predicted)
    # Limit extrapolation on the originally unprobed finger-only alternatives.
    ranked=x@np.asarray(calibration['coefficients'])
    eligible=(np.max(np.abs(commands[:,:,54:]-commands[:1,:,54:]),axis=(1,2))<.02)
    return np.where(eligible,predicted[0]+ranked,np.minimum(predicted,predicted[0]))


def ridge(x,y,penalty):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1])*penalty,x.T@y)


def fit(rows):
    x=np.concatenate([r[1] for r in rows])
    y=np.concatenate([r[2] for r in rows])
    groups=np.concatenate([np.repeat(r[0],len(r[2])) for r in rows])
    if len(set(groups))<3:
        raise ValueError('Insufficient distinct training works')
    scores=[]
    for penalty in (1.,4.,16.,64.):
        prediction=np.empty_like(y)
        for w in set(groups):
            i=groups==w
            prediction[i]=x[i]@ridge(x[~i],y[~i],penalty)
        scores.append((float(np.mean(np.abs(prediction-y))),penalty))
    error,penalty=min(scores)
    return dict(coefficients=ridge(x,y,penalty).tolist(),training_branches=len(y),
        grouped_mae=error,penalty=penalty,works=sorted(set(groups.tolist())))

# TEAM REFINEMENT LIBRARY — 조명희's V2–V6 functions (branch myeonghee, AILAB_w11_Career_V6.ipynb), copied verbatim
# Only the functions the final path needs are kept; team_refine() at the bottom wires them together.
# Inputs: zero-shot scores, image embeddings, concept dictionary, class-name embeddings, artist and title
# metadata, TEAM_TEXT (§2.4). No labels, and the style folder of image_filename is cut off by title_year().
import re
from scipy.linalg import solve
from scipy.special import logsumexp
from scipy.special import softmax as sp_softmax   # §2.2 defines its own softmax(); this library keeps scipy's

EPS=1e-12
BASE=dict(concept=.25,artist=3.,balance=1.,em=5,image=.5,temporal=1.,sigma=25.,
          artist_fit=0.,proto_center=0.,semantic=0.,missing=0.,kernel=0,blend=0.,
          artist_retain=1.,prior=1.,damping=0.)
EPS3=1e-8
FLOOR4 = 1e-8
SMALL=1e-8
EPS6=1e-8


def title_year(path):
    title=str(path).split("/",1)[-1].partition("_")[-1].rsplit(".",1)[0]
    years=re.findall(r"(?<!\d)(1[2-9]\d\d|20[0-2]\d)(?!\d)",title)
    return int(years[-1]) if years else -1

def group_mean(values, groups, counts):
    sums=np.zeros((len(counts),values.shape[1]),dtype=values.dtype)
    np.add.at(sums,groups,values)
    return sums/counts[:,None]

def unit(X):
    return X / np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-8)

def build_pool(scores, X, artists, titles, concepts, owners, text):
    _, group, count=np.unique(artists.astype(str),return_inverse=True,return_counts=True)
    count=count.astype(np.float32)
    own=np.array([title_year(t) for t in titles],dtype=np.float32)
    med=np.zeros(len(count),np.float32)
    for a in np.unique(group[own>0]):
        med[a]=np.median(own[(group==a)&(own>0)])
    years=np.where(own>0,own,med[group])
    X=X.astype(np.float32)
    Xc=unit(X-X.mean(0))
    C=scores.shape[1]
    sim=(100*X)@concepts.T
    concept=np.stack([logsumexp(sim[:,owners==c],axis=1)-np.log((owners==c).sum()) for c in range(C)],axis=1)
    centroids=np.stack([concepts[owners==c].mean(0) for c in range(C)])
    residual=concepts-centroids[owners]
    cov=residual.T@residual/len(residual)
    cov.flat[::len(cov)+1]+=.7*cov.diagonal().mean()
    target=.65*centroids+.35*text
    axes=unit(solve(cov,(target-target.mean(0)).T,assume_a="pos").T)
    semantic=Xc@axes.T
    semantic=semantic-semantic.mean(1,keepdims=True)
    semantic *= max(float(np.log(np.maximum(scores,EPS)).std()),1.)/max(float(semantic.std()),1e-6)
    # Cross-artist text and visual neighbours can provide distributional
    # year context when none of an artist's titles contains a date.
    artist_vis=unit(group_mean(Xc,group,count))
    concept_vis=unit(group_mean(sim-sim.mean(0),group,count))
    a_sim=.65*(artist_vis@artist_vis.T)+.35*(concept_vis@concept_vis.T)
    np.fill_diagonal(a_sim,-np.inf)
    good=med>0
    a_sim[:,~good]=-np.inf
    neighbors=np.argsort(-a_sim,axis=1)[:,:min(10,int(good.sum()))]
    n_weight=sp_softmax(np.take_along_axis(a_sim,neighbors,axis=1)/.055,axis=1)
    date_axis=np.arange(1200,2031,10,dtype=np.float32)
    artist_dates=np.exp(-.5*((med[:,None]-date_axis)/13)**2)
    artist_dates/=np.maximum(artist_dates.sum(1,keepdims=True),EPS)
    imputed=np.einsum("nk,nkd->nd",n_weight,artist_dates[neighbors])
    bins=np.abs(years[:,None]-date_axis).argmin(1)
    hist_kernel={bw:np.exp(-.5*((date_axis[:,None]-date_axis)/bw)**2).astype(np.float32)
                  for bw in (12,20,32,50)}
    hist_kernel={k: v/np.maximum(v.sum(axis=0),EPS) for k,v in hist_kernel.items()}
    return dict(log=np.log(np.clip(scores,EPS,None)),X=X,Xc=Xc,group=group,count=count,
                own=own,year=years,concept=concept.astype(np.float32),semantic=semantic,
                good=years>0,imputed_artist=imputed,bins=bins,hist_kernel=hist_kernel)

def refine_pool(pool,config):
    cfg=BASE|config
    Z0=pool["log"]+cfg["concept"]*pool["concept"]+cfg["semantic"]*pool["semantic"]
    if cfg.get("prompt",0):
        Z0=Z0+cfg["prompt"]*pool["frozen_prompt"]
    if cfg.get("artist_text",0):
        Z0=Z0+cfg["artist_text"]*pool["frozen_artist"]
    group,count,good=pool["group"],pool["count"],pool["good"]
    n,c=Z0.shape
    population=count[group]**-cfg["artist_fit"]
    X=pool["Xc"] if cfg["proto_center"] else pool["X"]
    own=pool["own"]
    y=pool["year"][good]
    date_weight=population[good]*np.where(own[good]>0,1.,cfg["artist_retain"])
    missing=~good
    if not missing.any():
        cfg["missing"]=0
    def e_step(Z):
        P=sp_softmax(Z,axis=1)
        M=group_mean(P,group,count)[group]
        Q=sp_softmax(Z+cfg["artist"]*np.log(M+EPS),axis=1)
        for _ in range(3 if cfg["balance"] else 0):
            mass=(Q*population[:,None]).sum(0) if cfg["prior"]!=1 else Q.sum(0)
            Q/=np.maximum(mass,EPS)**cfg["balance"]
            Q/=Q.sum(1,keepdims=True)
        return Q
    Q=e_step(Z0)
    for _ in range(int(cfg["em"])):
        Z=Z0.copy()
        mass=(Q*population[:,None]).astype(np.float32)
        if cfg["image"]:
            Z+=20*cfg["image"]*(X@unit(mass.T@X).T)
        if cfg["temporal"] and good.any():
            w=Q[good]*date_weight[:,None]
            wsum=np.maximum(w.sum(0),EPS)
            mu=(w*y[:,None]).sum(0)/wsum
            sigma=np.sqrt((w*(y[:,None]-mu)**2).sum(0)/wsum).clip(min=cfg["sigma"])
            ll=-.5*((y[:,None]-mu)/sigma)**2-np.log(sigma)
            ll=ll-ll.max(1,keepdims=True)
            if cfg["kernel"]:
                m=np.zeros((len(pool["hist_kernel"][int(cfg["kernel"])]),c),np.float32)
                np.add.at(m,pool["bins"][good],w)
                dens=pool["hist_kernel"][int(cfg["kernel"])]@(m/wsum)
                bg=dens.mean(1,keepdims=True)
                dens=(1-cfg["damping"])*dens+cfg["damping"]*bg
                kde=np.log(np.maximum(dens[pool["bins"][good]],1e-8))
                kde-=kde.max(1,keepdims=True)
                ll=(1-cfg["blend"])*ll+cfg["blend"]*kde
                if cfg["missing"]:
                    inferred=np.log(np.maximum(pool["imputed_artist"][group[missing]]@dens,1e-8))
                    inferred-=inferred.max(1,keepdims=True)
                    Z[missing]+=cfg["missing"]*cfg["temporal"]*inferred
            Z[good]+=cfg["temporal"]*ll
        Q=e_step(Z)
    return Q

def whitened_view(pool):
    if "whitened" not in pool:
        xc=pool["Xc"]
        cov=(xc.T@xc)/len(xc)
        eig,vec=np.linalg.eigh(cov)
        weight=(np.maximum(eig,0)+.7*np.mean(eig))**-.35
        pool["whitened"]=unit((xc@vec)*weight)
    return pool["whitened"]

def enhanced_refine(pool, config):
    cfg=BASE|dict(white=0.,graph=0.,decay=0.,separation=0.,start_sem=0.)|config
    group,count,good=pool["group"],pool["count"],pool["good"]
    n,c=pool["log"].shape
    population=count[group]**-cfg["artist_fit"]
    X=pool["Xc"] if cfg["proto_center"] else pool["X"]
    if cfg["white"]:
        W=whitened_view(pool)
    Z0=pool["log"]+cfg["concept"]*pool["concept"]+cfg["semantic"]*pool["semantic"]
    if cfg.get("prompt",0):
        Z0=Z0+cfg["prompt"]*pool["frozen_prompt"]
    if cfg.get("artist_text",0):
        Z0=Z0+cfg["artist_text"]*pool["frozen_artist"]
    if cfg["graph"]:
        if "artist_peer" not in pool:
            A=unit(group_mean(pool["Xc"],group,count))
            score=A@A.T
            np.fill_diagonal(score,-np.inf)
            index=np.argsort(-score,axis=1)[:,:8]
            pool["artist_peer"]=(index,sp_softmax(np.take_along_axis(score,index,axis=1)/.06,axis=1))
        ix,wt=pool["artist_peer"]
    y=pool["year"][good]
    own=pool["own"][good]>0
    date_weight=population[good]*np.where(own,1.,cfg["artist_retain"])
    missing=~good

    def estep(Z):
        P=sp_softmax(Z,axis=1)
        M=group_mean(P,group,count)
        if cfg["graph"]:
            other=np.einsum("nk,nkc->nc",wt,M[ix])
            M=(1-cfg["graph"])*M+cfg["graph"]*other
        Q=sp_softmax(Z+cfg["artist"]*np.log(M[group]+EPS),axis=1)
        for _ in range(3 if cfg["balance"] else 0):
            stat=Q.sum(0) if cfg["prior"]==1 else population@Q
            Q/=np.maximum(stat,EPS)**cfg["balance"]
            Q/=Q.sum(1,keepdims=True)
        return Q

    Q=estep(Z0+cfg["start_sem"]*pool["semantic"])
    for _ in range(int(cfg["em"])):
        Z=Z0.copy()
        mass=(Q*population[:,None]).astype(np.float32)
        if cfg["image"]:
            proto=unit(mass.T@X)
            vs=X@proto.T
            if cfg["white"]:
                wp=unit(mass.T@W)
                ws=W@wp.T
                # Align the two views by means of their row-centered score spread.
                vs0=vs-vs.mean(1,keepdims=True)
                ws-=ws.mean(1,keepdims=True)
                vs=(1-cfg["white"])*vs0+cfg["white"]*ws*(vs0.std()/max(ws.std(),1e-8))
            Z+=20*cfg["image"]*vs
        if cfg["temporal"] and good.any():
            w=Q[good]*date_weight[:,None]
            if cfg["decay"]:
                w=w**(1+cfg["decay"])
            ws=w.sum(0).clip(min=EPS)
            mu=(w*y[:,None]).sum(0)/ws
            sigma=np.sqrt((w*(y[:,None]-mu)**2).sum(0)/ws).clip(min=cfg["sigma"])
            ll=-.5*((y[:,None]-mu)/sigma)**2-np.log(sigma)
            if cfg["separation"]:
                dist=(y[:,None]-mu)/sigma
                robust=-1.5*np.log1p(dist**2/2)-np.log(sigma)
                ll=(1-cfg["separation"])*ll+cfg["separation"]*robust
            ll-=ll.max(1,keepdims=True)
            if cfg["kernel"]:
                K=pool["hist_kernel"][int(cfg["kernel"])]
                histogram=np.zeros((len(K),c),np.float32)
                np.add.at(histogram,pool["bins"][good],w)
                D=K@(histogram/ws)
                D=(1-cfg["damping"])*D+cfg["damping"]*D.mean(1,keepdims=True)
                dk=np.log(np.maximum(D[pool["bins"][good]],1e-8))
                dk-=dk.max(1,keepdims=True)
                ll=(1-cfg["blend"])*ll+cfg["blend"]*dk
                if cfg["missing"] and missing.any():
                    ik=np.log(np.maximum(pool["imputed_artist"][group[missing]]@D,1e-8))
                    ik-=ik.max(1,keepdims=True)
                    Z[missing]+=cfg["temporal"]*cfg["missing"]*ik
            Z[good]+=cfg["temporal"]*ll
        Q=estep(Z)
    return Q

def common_refine(pool, candidate):
    if "members" in candidate:
        outputs=[common_refine(pool,m) for m in candidate["members"]]
        if "weights" in candidate:
            return np.einsum("m,mnc->nc",np.asarray(candidate["weights"],dtype=np.float32),
                             np.stack(outputs),optimize=False)
        return np.mean(outputs,axis=0)
    return enhanced_refine(pool,candidate["config"]) if candidate["family"]=="enhanced" else refine_pool(pool,candidate["config"])

def add_frozen(pool, artist, classes, frozen):
    P,names,artists,A=frozen
    order={s:i for i,s in enumerate(artists)}
    index=np.array([order.get(s.strip().lower(),-1) for s in artist])
    cls=np.asarray(classes).astype(str)
    assert A.shape[-1]==len(cls)
    prob=pool["X"]@P.T*100
    prompt=np.stack([logsumexp(prob[:,names==c],axis=1)-np.log((names==c).sum()) for c in cls],axis=1)
    artist_value=A.mean(0)[index].copy()
    artist_value[index<0]=0
    for key,value in (("frozen_prompt",prompt),("frozen_artist",artist_value)):
        centered=value-value.mean(1,keepdims=True)
        centered-=centered.mean(0)
        pool[key]=centered/max(centered.std(),1e-6)*np.std(pool["log"]-pool["log"].mean(1,keepdims=True))

def center(x):
    return x-x.mean(axis=1,keepdims=True)

def phase_conditioned(pool, evidence, cfg, spec):
    opt=BASE|cfg
    h=pool["group"]
    count=pool["count"]
    good=pool["good"]
    X=pool["X"]
    W=pool["phase_inside"]
    XS=pool["phase_whitened"]
    prob0=(pool["log"]+opt["concept"]*pool["concept"]+
           opt["semantic"]*pool["semantic"]+
           cfg.get("prompt",0.)*pool["frozen_prompt"])
    num=prob0.shape[1]
    y=pool["year"][good]
    weights=count[h]**-opt["artist_fit"]
    date_weight=weights[good]*np.where(pool["own"][good]>0,1.,opt["artist_retain"])
    purity=spec.get("purity",.3)

    def estep(z):
        probe=sp_softmax(z,axis=1)
        mass=np.zeros((len(count),num),dtype=np.float32)
        np.add.at(mass,h,probe)
        raw=mass[h]-probe
        majority=(raw+spec.get("shrink",2.)*probe)/(count[h,None]-1+spec.get("shrink",2.))
        local=W@probe
        local=np.where(local.sum(1,keepdims=True)>EPS3,local,majority)
        weight=spec.get("local",.25)
        votes=(1-weight)*majority+weight*local
        uncertainty=-(votes*np.log(votes+EPS3)).sum(1,keepdims=True)/np.log(num)
        z=z+opt["artist"]*(1-purity*uncertainty)*np.log(votes+EPS3)
        Q=sp_softmax(z,axis=1)
        for _ in range(3):
            mass=Q.sum(0) if not spec.get("equal_artist",0.) else weights@Q
            Q=Q/(np.maximum(mass,EPS3)**opt["balance"])
            Q=Q/Q.sum(1,keepdims=True)
        return Q

    Q=estep(prob0+spec.get("start",0.)*center(np.log(evidence+EPS3)))
    for _ in range(opt["em"]):
        Z=prob0.copy()
        if opt["image"]:
            weighted=Q*weights[:,None]
            raw=X@unit(weighted.T@X).T
            white=XS@unit(weighted.T@XS).T
            raw,white=center(raw),center(white)
            white=white*(raw.std()/max(white.std(),EPS3))
            white_weight=cfg.get("white",.6)
            Z+=20*opt["image"]*((1-white_weight)*raw+white_weight*white)
        if opt["temporal"] and good.any():
            wt=Q[good]*date_weight[:,None]
            wsum=wt.sum(0).clip(min=EPS3)
            mu=(wt*y[:,None]).sum(0)/wsum
            sig=np.sqrt((wt*(y[:,None]-mu)**2).sum(0)/wsum).clip(min=opt["sigma"])
            ll=-.5*((y[:,None]-mu)/sig)**2-np.log(sig)
            if opt["kernel"]:
                K=pool["hist_kernel"][int(opt["kernel"])]
                hist=np.zeros((len(K),num),np.float32)
                np.add.at(hist,pool["bins"][good],wt)
                D=K@(hist/wsum)
                D=(1-opt["damping"])*D+opt["damping"]*D.mean(1,keepdims=True)
                kde=np.log(np.maximum(D[pool["bins"][good]],EPS3))
                frac=spec.get("kernel_mix",.45)
                ll=(1-frac)*(ll-ll.max(1,keepdims=True))+frac*(kde-kde.max(1,keepdims=True))
            Z[good]+=opt["temporal"]*(ll-ll.max(1,keepdims=True))
        Q=estep(Z)
    return Q

def attach_crossmodal(S, pool, example, example_owners, artist_based, artist_index):
    from scipy.special import logsumexp
    similarity=(pool["X"]@example.T)*100
    example_score=np.stack([logsumexp(similarity[:,example_owners==k],axis=1)
                            -np.log((example_owners==k).sum()) for k in range(S["P"].shape[1])],axis=1)
    artist_score=artist_based[artist_index].copy()
    artist_score[artist_index<0]=0.
    Q=S["P"]
    _,g=np.unique(S["artist"],return_inverse=True)
    counts=np.bincount(g)
    artist_prior=(Q/counts[g,None]).sum(0)/len(counts)
    def standard(mat,subtract_mean=True):
        mat=center(mat)
        if subtract_mean:
            mat-=mat.mean(0,keepdims=True)
        return mat/max(float(mat.std()),EPS3)
    S["example_score"]=standard(example_score)
    S["name_score"]=standard(artist_score)
    S["prior_artist"]=artist_prior

def contrastive_refine(S, p, cfg):
    A=S["example_score"]
    N=S["name_score"]
    w=cfg.get("agreement",0.)
    a_proba=sp_softmax(A,axis=1)
    n_proba=sp_softmax(N,axis=1)
    consensus=np.sqrt(a_proba*n_proba)
    consensus=center(np.log(np.maximum(consensus,EPS3)))
    # Contrast two frozen text views as confidence-weighted style experts.
    D=(1-w)*(cfg.get("example",0.)*A+cfg.get("name",0.)*N)+w*consensus
    uncertain=(1-cfg.get("margin",.5)*S["gap"])*(1+cfg.get("entropy",0.)*S["entropy"])
    prior=cfg.get("prior",0.)*np.log(np.maximum(S["prior_artist"],EPS3))
    prior+=cfg.get("size_prior",0.)*np.log((S["prior"]+EPS3)/(S["prior_artist"]+EPS3))
    output=sp_softmax(np.log(p+EPS3)+uncertain*D-prior,axis=1)
    return output

def phase_prediction(pool,base,row):
    q=phase_conditioned(pool,base,row["config"],row["spec"])
    return (1-row["weight"])*base+row["weight"]*q

def style_atlas(pool, posterior, strength=0.5):
    """Estimate visual style prototypes and subtract all votes by the query artist."""
    x = whitened_view(pool).astype(np.float32)
    artists = pool["group"]
    sizes = pool["count"]
    confidence = posterior.max(1)
    groups = np.arange(len(sizes))
    weight = posterior**2 * ((0.25 + 0.75*confidence) / sizes[artists]**strength)[:,None]
    votes = weight.T @ x
    local = np.empty((len(groups), posterior.shape[1], x.shape[1]), np.float32)
    for artist in groups:
        mask = artists == artist
        local[artist] = votes - weight[mask].T @ x[mask]
    local /= np.maximum(np.linalg.norm(local, axis=2, keepdims=True), FLOOR4)
    evidence = np.empty_like(posterior)
    for artist in groups:
        mask = artists == artist
        evidence[mask] = x[mask] @ local[artist].T
    evidence = evidence - evidence.mean(0)
    evidence = evidence - evidence.mean(1, keepdims=True)
    return evidence / max(evidence.std(), FLOOR4)

def cross_artist_gallery(pool, posterior, k=90):
    """Find donors per style. A donor's strength depends on its existing pseudo score."""
    x = whitened_view(pool).astype(np.float32)
    raw = pool["Xc"]
    group = pool["group"]
    size = pool["count"]
    q = posterior
    # Artists with many paintings get up to three exemplars per style.
    cap = 4
    donors = []
    for c in range(q.shape[1]):
        artist_ix = np.lexsort((-q[:,c], group))
        same = np.r_[False,group[artist_ix[1:]] == group[artist_ix[:-1]]]
        seq = np.arange(len(artist_ix))
        start = np.maximum.accumulate(np.where(same,0,seq))
        candidates = artist_ix[(seq-start)<cap]
        candidates = candidates[np.argsort(-q[candidates,c])[:min(k,len(candidates))]]
        donors.append(candidates)
    evidence = {}
    for mode, blend, era in [("image",0.25,0.),("whitened",0.85,0.),("chronology",0.55,0.15)]:
        scores=[]
        for c,d in enumerate(donors):
            sim = (1-blend)*(raw @ raw[d].T) + blend*(x @ x[d].T)
            same = group[:,None] == group[d]
            if era:
                year = pool["year"]
                known = (year[:,None]>0)&(year[d]>0)
                diff = np.minimum(np.abs(year[:,None]-year[d])/75,2.)
                sim -= era*diff*known
            sim += .045*np.log(q[d,c]+FLOOR4)
            sim -= .016*np.log(size[group[d]])
            sim[same] = -np.inf
            scores.append(sim)
        for neighbors in (4,12,26):
            nstats = np.stack([np.partition(m,-neighbors,axis=1)[:,-neighbors:].mean(1)
                               for m in scores],axis=1)
            nstats -= nstats.mean(0)
            nstats -= nstats.mean(1, keepdims=True)
            evidence[(mode,neighbors)] = nstats / max(float(nstats.std()),FLOOR4)
    return evidence

def alpha_atlas(pool, posterior):
    """Estimate class densities in the reduced style-score space, excluding each artist."""
    base = np.concatenate([pool["log"],pool["semantic"],pool["frozen_prompt"],
                           pool["concept"]],axis=1).astype(np.float64)
    base -= base.mean(0)
    base /= np.maximum(base.std(0),FLOOR4)
    group = pool["group"]
    size = pool["count"]
    n,dim=base.shape
    p = posterior**2 / np.sqrt(size[group,None])
    evidence={}
    for ridge in (.2,1.,4.):
        cov = (base.T@base)/n + ridge*np.eye(dim)
        # The shared feature covariance is estimated with no assignment labels.
        factor = np.linalg.cholesky(cov)
        w = np.linalg.solve(factor,base.T).T
        totals=p.T@w
        masses=p.sum(0)
        out=np.empty_like(p)
        for a in range(len(size)):
            index=group==a
            pd=p[index]
            wd=w[index]
            means=(totals-pd.T@wd)/np.maximum(masses-pd.sum(0),FLOOR4)[:,None]
            out[index]=wd@means.T-.5*(means**2).sum(1)
        out-=out.mean(0)
        out-=out.mean(1, keepdims=True)
        evidence[ridge]=out/max(float(out.std()),FLOOR4)
    return evidence

def prepare_atlas(pool, base, v3):
    return dict(base=base,v3=v3,style=style_atlas(pool,v3),
                gallery=cross_artist_gallery(pool,v3),density=alpha_atlas(pool,v3))

def atlas_predict(atlas,cfg):
    p=atlas["v3"]
    root=(1-cfg.get("mix_base",0.))*p+cfg.get("mix_base",0.)*atlas["base"]
    q=np.sort(root,axis=1)
    margin=q[:,-1:]-q[:,-2:-1]
    uncertainty=1-cfg.get("gate",0.)*margin
    f=np.log(root+FLOOR4)
    f=f + uncertainty * (cfg.get("style",0.)*atlas["style"]
                           +cfg.get("gallery",0.)*atlas["gallery"][(cfg.get("view","image"),cfg.get("k",12))]
                           +cfg.get("density",0.)*atlas["density"][cfg.get("ridge",1.)])
    result=sp_softmax(f,axis=1)
    if cfg.get("prior",0.):
        result/=np.maximum(result.mean(0),FLOOR4)**cfg["prior"]
        result/=result.sum(1,keepdims=True)
    return result

def portfolio_transport(pool, posterior):
    grp=pool["group"]
    count=pool["count"]
    n,c=posterior.shape
    summed=np.zeros((len(count),c),np.float32)
    np.add.at(summed,grp,posterior)
    artist=summed/count[:,None]
    log=np.log(artist+FLOOR4)
    # The same predicted style may have a different mass per painting and per artist.
    portfolio_mass=artist.mean(0)
    picture_mass=posterior.mean(0)
    conf=artist.max(1,keepdims=True)
    style=log-log.mean(1,keepdims=True)
    return dict(style=style[grp],shift=np.log((picture_mass+FLOOR4)/(portfolio_mass+FLOOR4)),
                conf=conf[grp],artist=grp)

def v4_posterior(atlas,row,pool):
    p=atlas_predict(atlas,row["config"])
    return sp_softmax(np.log(p+SMALL)+row["extra"]["mass_shift"]*portfolio_transport(pool,atlas["v3"])["shift"],axis=1)

def correct(q,raw,group,count,sig,cfg):
    mass=q.mean(0)
    votes=np.zeros((len(count),q.shape[1]), np.float32)
    np.add.at(votes,group,q)
    arts=votes/count[:,None]
    artist_mass=arts.mean(0)
    power=cfg.get("power",0.)
    # Estimate a class-mass adjustment among the ambiguous examples.
    margin=np.diff(np.sort(q,axis=1)[:,-2:],axis=1)
    uncertainty=(1-margin)**cfg.get("gate",.7)
    ambiguous=(q*uncertainty).sum(0)/max(uncertainty.sum(),1e-8)
    delta=sum(cfg.get(k,0.)*s for k,s in sig.items())
    logit=np.log(q+1e-8)+uncertainty*(delta+power*np.log((mass+1e-8)/(ambiguous+1e-8)))
    logit+=cfg.get("bias",0.)*np.log((mass+1e-8)/(artist_mass+1e-8))
    logit+=cfg.get("temperature",0.)*np.log(raw+1e-8)*uncertainty
    for _ in range(cfg.get("steps",0)):
        q=sp_softmax(logit,axis=1)
        adj=np.log(np.maximum(q.mean(0),1e-8)/np.maximum(mass,1e-8))
        logit=logit-cfg.get("relax",.6)*adj
    return sp_softmax(logit,axis=1)

def career_signal(pool, q, persistence, spread, visual):
    groups=pool["group"]
    own=pool["own"]
    x=pool["Xc"]
    result=np.zeros_like(q)
    for a in range(len(pool["count"])):
        idx=np.flatnonzero(groups==a)
        if len(idx)<3:
            continue
        dated=idx[own[idx]>0]
        if len(dated)<3 or np.unique(own[dated]).size<2:
            continue
        years,inverse=np.unique(own[dated],return_inverse=True)
        count=np.bincount(inverse)[:,None]
        qdate=np.zeros((len(years),q.shape[1]), dtype=np.float64)
        np.add.at(qdate,inverse,q[dated])
        qdate/=count
        # Compute messages from earlier/later work. Each year's own evidence is
        # withheld in the message applied to works from that year.
        emission=sp_softmax(.55*np.log(qdate+EPS6),axis=1)
        prior=np.maximum(emission.mean(0),EPS6)
        prior/=prior.sum()
        left=np.repeat(prior[None,:],len(years),axis=0)
        right=left.copy()
        keeps=persistence*np.exp(-np.diff(years)/spread)
        for i,keep in enumerate(keeps,1):
            msg=left[i-1]*emission[i-1]
            left[i]=keep*msg/msg.sum()+(1-keep)*prior
        for i in range(len(years)-2,-1,-1):
            msg=right[i+1]*emission[i+1]
            keep=keeps[i]
            right[i]=keep*msg/msg.sum()+(1-keep)*prior
        signals=np.log(left+EPS6)+np.log(right+EPS6)-2*np.log(prior+EPS6)
        # Reliability of a time slice decreases when adjacent years are sparse.
        reliability=np.minimum(1.,.35+count[:,0]/6.)
        if visual:
            anchor=np.zeros((len(years),x.shape[1]),np.float32)
            np.add.at(anchor,inverse,x[dated])
            anchor/=np.maximum(np.linalg.norm(anchor,axis=1,keepdims=True),EPS6)
            similarity=x[idx]@anchor.T
            mixture=sp_softmax(similarity/.10,axis=1)
            result[idx]=visual*(mixture@(signals*reliability[:,None]))
        result[dated]=signals[inverse]*reliability[inverse,None]
    return np.clip(result,-4,4)

def confidence_correct(q, evidence, weight, gate, floor=0.):
    top=np.partition(q,-2,axis=1)[:,-2:]
    gap=(top[:,1]-top[:,0])[:,None]
    certainty=np.maximum(1-gate*gap,floor)
    return sp_softmax(np.log(q+EPS6)+weight*certainty*evidence,axis=1)

def agreement_signal(pool, q, alternative, neighbor_count=12, bandwidth=.12):
    # Compare each painting's own posterior with the style shift observed on
    # visually related paintings by the same artist.
    group=pool["group"]
    year=pool["own"]
    X=pool["Xc"]
    D=np.log(alternative+EPS6)-np.log(q+EPS6)
    D-=D.mean(1,keepdims=True)
    out=np.zeros_like(q)
    for artist in range(len(pool["count"])):
        ix=np.flatnonzero(group==artist)
        if len(ix)<2:
            continue
        a=X[ix]@X[ix].T
        years=year[ix]
        typical=(years[:,None]>0)&(years[None,:]>0)
        a-=.16*np.minimum(np.abs(years[:,None]-years[None,:])/12,2)*typical
        np.fill_diagonal(a,-np.inf)
        k=min(neighbor_count,len(ix)-1)
        top=np.argpartition(a,-k,axis=1)[:,-k:]
        w=sp_softmax(np.take_along_axis(a,top,axis=1)/bandwidth,axis=1)
        consensus=np.einsum("ij,ijk->ik",w,D[ix[top]])
        out[ix]=consensus
    return np.clip(out,-3,3)

def predict_career(q, signals, config):
    career, agreement=signals
    return confidence_correct(q, career+config["agreement"]*agreement,
                              config["strength"],config["gate"])


# ---- wiring (soyeon): the V6 "course data only" path of the myeonghee branch ----------------------
def team_refine(scores, X, artists, titles, cfg, stages=("v6",)):
    """Return {stage: probabilities} for the requested stages of V2 -> V3 -> V4 -> V5 -> V6."""
    concepts = DATA["concept_embeddings"].astype(np.float32)
    pool = build_pool(scores, X, artists, titles, concepts, DATA["concept_owner"],
                      DATA["class_text_embeddings"].astype(np.float32))
    add_frozen(pool, artists, DATA["class_names"],
               (TEAM_TEXT["prompt"], TEAM_TEXT["prompt_style"], TEAM_TEXT["artists"], TEAM_TEXT["artist_evidence"][:2]))
    out = {}
    # V2: soyeon's artist + title-year EM and dongyun's text evidence, two members mixed 3:1
    base = common_refine(pool, cfg["v2"])
    out["v2"] = base
    if stages == ("v2",):
        return out
    # V3: artist-name / painter-prompt evidence, stronger where the V2 prediction is unsure
    n = len(scores)
    pool["phase_inside"] = csr_matrix((n, n), dtype=np.float32)   # local=0 in the selected setting
    pool["phase_whitened"] = whitened_view(pool)
    margin = np.diff(np.sort(base, axis=1)[:, -2:], axis=1)
    entropy = -(base * np.log(np.maximum(base, 1e-8))).sum(1, keepdims=True) / np.log(base.shape[1])
    ctx = dict(P=base, artist=pool["group"], prior=base.mean(0), gap=margin, entropy=entropy)
    lookup = {a: i for i, a in enumerate(TEAM_TEXT["artists"])}
    which = np.array([lookup.get(a.strip().lower(), -1) for a in artists])
    attach_crossmodal(ctx, pool, TEAM_TEXT["reference"], TEAM_TEXT["reference_style"],
                      TEAM_TEXT["artist_evidence"][-1], which)
    v3 = contrastive_refine(ctx, phase_prediction(pool, base, cfg["v3"]["phase"]), cfg["v3"]["config"])
    out["v3"] = v3
    # V4: style evidence from other artists' paintings (each artist left out of its own prototypes)
    atlas = prepare_atlas(pool, base, v3)
    v4 = v4_posterior(atlas, cfg["v4"], pool)
    out["v4"] = v4
    # V5 (course data only): shift class mass among the uncertain paintings
    v5 = correct(sp_softmax(np.log(v4 + SMALL), axis=1), v4, pool["group"], pool["count"], {}, cfg["v5"])
    out["v5"] = v5
    # V6: messages along each artist's dated career + disagreement with an alternative EM run
    alt = enhanced_refine(pool, cfg["v6"]["alternative"])
    h = career_signal(pool, v5, cfg["v6"]["persistence"], cfg["v6"]["spread"], cfg["v6"]["visual"])
    a = agreement_signal(pool, v5, alt)
    out["v6"] = predict_career(v5, (h, a), cfg["v6"]["config"])
    return out

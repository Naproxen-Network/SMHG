"""Recompute Fig. 2 from pre-indexed chambers and check every rounded value."""
from pathlib import Path
import sys, gzip, json
import numpy as np
from scipy.sparse import csr_matrix

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent))
from core.senate_loader import build_senate_smhg, build_house_smhg

def incidence(g,l):
    ij=[(node,idx) for idx,edge in enumerate(g.hyperedges[l]) for node in edge]
    i,j=zip(*ij)
    return csr_matrix((np.ones(len(i)),(i,j)),shape=(g.n,len(g.hyperedges[l])))

def stats(g):
    rng=np.random.RandomState(99)
    weights=[g.sample_all_weights(rng) for _ in range(500)]
    A,B=(incidence(g,i) for i in (0,1))
    W,U=(np.stack([w[i] for w in weights],axis=1) for i in (0,1))
    p,q=A@W,B@U
    z=np.asarray(A.sum(axis=0)).T
    r,s=A@(W*z),B@(U*np.asarray(B.sum(axis=0)).T)
    # Each column is a realization. For node v and committee i, remove
    # the focal node's own bill exposure from the committee exposure.
    cc=A@(W*(A.T@q))-p*q
    denom=np.asarray(A.sum(axis=1))*(A@(z-1))
    cl=np.divide(cc,denom,out=np.zeros_like(cc),where=denom>0)
    # Committee/bill pairs incident to v contribute their intersection size
    # times their current weights.
    C=(A.T@B).toarray()
    ov=np.zeros_like(p)
    for v in range(g.n):
        ia=A.indices[A.indptr[v]:A.indptr[v+1]]
        ib=B.indices[B.indptr[v]:B.indptr[v+1]]
        if len(ia) and len(ib):
            ov[v]=(W[ia]*(np.einsum('ij,jt->it', C[np.ix_(ia,ib)], U[ib]))).sum(axis=0)/np.sqrt(p[v]*q[v])
    return dict(hd_0=p,hd_1=q,str_0=r,str_1=s,ov_01=ov,cl_01=cl)


if __name__ == "__main__":
    for name, builder, index in [("Senate", build_senate_smhg, 6), ("House", build_house_smhg, 7)]:
        with gzip.open(base / "data" / f"fig{index}_data.json.gz", "rt") as f:
            archive = json.load(f)
        graph, info = builder(seed=42, max_edges_per_layer=800)
        assert archive["network_info"]["n_layer1_edges"] == info["n_layer1_edges"] == 800
        for key, values in stats(graph).items():
            error = np.max(np.abs(np.asarray(archive[key]) - values.T.ravel()))
            print(name, key, values.size, error)
            assert error <= 5.01e-7

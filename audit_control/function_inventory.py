"""Read-only independent full upstream path inventory and loss policy audit.
Do not import candidate code. Missing classification is not completion.
"""
import ast,json,subprocess,sys,collections
from pathlib import Path
def git(*args):return subprocess.check_output(["git",*args])
def objects(ref):
    out={}
    for row in git("ls-tree","-r","-z",ref).split(b"\0"):
        if row:
            meta,path=row.split(b"\t",1);out[path.decode()]=meta.decode().split()
    return out
def read(ref,path):return git("show",ref+":"+path).decode()
def main(official,fork,candidate,output):
    a,b,c=map(objects,(official,fork,candidate))
    assert a==b
    anchors=json.loads(read(candidate,"katatank/upstream_interfaces.json"))["interfaces"]
    entries=[]
    for p,meta in sorted(a.items()):
        assert c.get(p)==meta,p
        anchor=anchors.get(p)
        if anchor:assert anchor["oid"]==meta[2],p
        entries.append(dict(path=p,mode=meta[0],type=meta[1],oid=meta[2],preservation="byte_identical",adaptation="referenced_not_certified" if anchor else "retained_unclassified"))
    source=ast.parse(read(official,"python/katago/train/metrics_pytorch.py"))
    cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=="Metrics")
    methods={n.name for n in cls.body if isinstance(n,ast.FunctionDef) and n.name.startswith("loss_")}
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="metrics_dict_batchwise_single_heads_output")
    sum_node=next(n.value for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="loss_sum" for t in n.targets))
    terms={n.id for n in ast.walk(sum_node) if isinstance(n,ast.Name) and n.id.startswith("loss_")}
    policy=ast.parse(read(candidate,"katatank/loss_policy.py"))
    def get(name):
        return ast.literal_eval(next(n.value for n in policy.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)))
    m,t=get("METHODS"),get("TERMS")
    assert methods==set(m),(methods-set(m),set(m)-methods)
    assert terms==set(t),(terms-set(t),set(t)-terms)
    assert {k for k,v in m.items() if v=="active"}=={"loss_policy_player_samplewise","loss_value_samplewise","loss_td_value_samplewise"}
    assert {k for k,v in t.items() if v=="active"}=={"loss_policy_player","loss_value","loss_td_value1","loss_td_value2","loss_td_value3"}
    assert {k for k,v in t.items() if v=="conditional_active"}=={"loss_qvalues_winloss","loss_policy_player_soft","loss_shortterm_value_error","loss_policy_opponent","loss_policy_opponent_soft","loss_futurepos","loss_variance_time","loss_longoptimistic_policy","loss_shortoptimistic_policy"}
    assert {k for k,v in m.items() if v=="conditional_active"}=={"loss_shortterm_value_error_samplewise","loss_policy_opponent_samplewise","loss_futurepos_samplewise","loss_variance_time_samplewise"}
    assert t["loss_qvalues_score"]=="disabled_go"
    assert set(m.values())<={"active","pending","disabled_go","partial_q_winloss","conditional_active"}
    assert set(t.values())<={"active","pending","disabled_go","conditional_active"}
    summary=dict(original_paths=len(entries),changed_original_paths=0,path_adaptation=dict(collections.Counter(x["adaptation"] for x in entries)),loss_methods=dict(collections.Counter(m.values())),loss_terms=dict(collections.Counter(t.values())),release="BLOCKED")
    Path(output).write_text(json.dumps(dict(summary=summary,paths=entries,methods=m,terms=t),indent=2)+"\n")
    print(json.dumps(summary))
if __name__=="__main__":main(*sys.argv[1:5])

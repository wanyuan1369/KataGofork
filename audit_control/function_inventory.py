"""Read-only independent full upstream path inventory and loss policy audit.
Do not import candidate code. Missing classification is not completion.
"""
import ast,json,subprocess,sys,collections,io,hashlib
from pathlib import Path
def git(*args):return subprocess.check_output(["git",*args])
def objects(ref):
    out={}
    for row in git("ls-tree","-r","-z",ref).split(b"\0"):
        if row:
            meta,path=row.split(b"\t",1);out[path.decode()]=meta.decode().split()
    return out
def read(ref,path):return git("show",ref+":"+path).decode()
def source_blobs(entries):
    # Batch by immutable blob ID. Never open a candidate working-tree path.
    ordered=[item for item in entries if item["path"].startswith("python/") and item["path"].endswith(".py")
             or item["path"].startswith("cpp/") and not item["path"].startswith("cpp/external/")
             and item["path"].endswith((".h",".cpp"))]
    req=b"".join((item["oid"]+"\n").encode() for item in ordered)
    data=io.BytesIO(subprocess.check_output(["git","cat-file","--batch"],input=req))
    for item in ordered:
        oid,kind,size=data.readline().split()
        src=data.read(int(size))
        if oid.decode()!=item["oid"] or kind!=b"blob" or len(src)!=int(size) or data.read(1)!=b"\n":
            raise ValueError("source inventory object mismatch")
        yield item,src

def symbol_inventory(entries):
    from tree_sitter import Language,Parser
    import tree_sitter_cpp
    parser=Parser(Language(tree_sitter_cpp.language()))
    totals=collections.Counter()
    for item,src in source_blobs(entries):
        definitions=[]
        item["definitions"]=definitions
        item["execution"]="not_assessed_by_source_inventory"
        def add(name,start,end,body):
            definitions.append(dict(name=name,lines=[start,end],sha256=hashlib.sha256(body).hexdigest()))
        if item["path"].endswith(".py"):
            lines=src.splitlines(keepends=True)
            def py(node,scope):
                if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    scope=scope+[node.name]
                    if not isinstance(node,ast.ClassDef):
                        first=min([node.lineno]+[d.lineno for d in node.decorator_list])
                        add(".".join(scope),first,node.end_lineno,b"".join(lines[first-1:node.end_lineno]))
                for child in ast.iter_child_nodes(node):py(child,scope)
            py(ast.parse(src,filename=item["path"]),[])
            lang="python"
        else:
            root=parser.parse(src).root_node
            errors=[]
            def cpp(node,scope):
                if node.is_error or node.is_missing:
                    errors.append(node.start_point.row+1)
                if node.type in ("class_specifier","struct_specifier","namespace_definition"):
                    name=node.child_by_field_name("name")
                    if name:scope=scope+[name.text.decode()]
                if node.type=="function_definition":
                    decl=node.child_by_field_name("declarator")
                    while decl is not None and decl.child_by_field_name("declarator") is not None:
                        decl=decl.child_by_field_name("declarator")
                    name=decl.text.decode() if decl else "<unresolved>"
                    add("::".join(scope+[name]),node.start_point.row+1,node.end_point.row+1,node.text)
                for child in node.children:cpp(child,scope)
            cpp(root,[])
            if errors or root.has_error:
                item["parse_warnings"]=sorted(set(errors))
                totals["cpp_files_with_warnings"]+=1
            lang="cpp"
        totals[lang+"_files"]+=1
        totals[lang+"_definitions"]+=len(definitions)
    checks={item["path"]:{d["name"] for d in item["definitions"]} for item in entries if "definitions" in item}
    for path,required in (("python/shuffle.py",{"merge_bucket","shardify","run_two_phase_shuffle"}),
                          ("python/katago/game/board.py",{"Board.play","Board.undo"}),
                          ("cpp/game/board.cpp",{"Board::playMove"}),
                          ("cpp/search/search.cpp",{"Search::runWholeSearch"})):
        if required-checks[path]:raise ValueError(f"inventory lost {path} {required-checks[path]}")
    return dict(totals)

def main(official,fork,candidate,output):
    a,b,c=map(objects,(official,fork,candidate))
    if a!=b:raise ValueError("fork changed")
    anchors=json.loads(read(candidate,"katatank/upstream_interfaces.json"))["interfaces"]
    entries=[]
    for p,meta in sorted(a.items()):
        if c.get(p)!=meta:raise ValueError("original path changed: "+p)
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
    summary=dict(symbols=symbol_inventory(entries),original_paths=len(entries),changed_original_paths=0,path_adaptation=dict(collections.Counter(x["adaptation"] for x in entries)),loss_methods=dict(collections.Counter(m.values())),loss_terms=dict(collections.Counter(t.values())),release="BLOCKED")
    Path(output).write_text(json.dumps(dict(summary=summary,paths=entries,methods=m,terms=t),indent=2)+"\n")
    print(json.dumps(summary))
if __name__=="__main__":main(*sys.argv[1:5])

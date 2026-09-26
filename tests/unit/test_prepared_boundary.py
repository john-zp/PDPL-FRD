"""Local invented JSON fixtures verify separation of preparation and training."""
import json
import hashlib
from pathlib import Path
import pytest
from pdpl_frd.canonical.public_io import load_prepared
from pdpl_frd.canonical_data import canonical_bytes


def make_inputs(root):
    root.mkdir(exist_ok=True)
    files={}
    for role, labels, indices in [("known_train",[0,1],[0,1]),("progressive_train",[0,1,-1],[0,1,2]),("validation",[0,1],[0,1])]:
        value={"sample_ids":[role+str(i) for i in indices],"texts":["invented dummy"]*len(labels),
               "group_keys":[["all"]]*len(labels),"observed_labels":labels,"original_indices":indices}
        if role=="known_train":value["sample_ids"]=["progressive_train0","progressive_train1"]
        payload=(json.dumps(value)+"\n").encode()
        path=root/(role+".json");path.write_bytes(payload)
        files[role]={"path":path.name,"sha256":hashlib.sha256(payload).hexdigest()}
    mask={"dataset":"amazon_cg_or","seed":42,"line":"B","R":{"indices":[0]},"K":{"indices":[1]},"U":{"indices":[2]}}
    mask["mask_sha256"]=hashlib.sha256(canonical_bytes(mask)).hexdigest()
    value={"schema_version":1,"identity":{"dataset":"amazon_cg_or","seed":42,"line":"B"},"mask":mask,"files":files}
    path=root/"prepared.json";path.write_text(json.dumps(value))
    return path


def test_known_loader_does_not_open_u(tmp_path):
    path=make_inputs(tmp_path)
    (tmp_path/"progressive_train.json").unlink()
    result=load_prepared(path,"known_train")
    assert result.train.observed_labels==(0,1)
    assert result.provenance["training_view"]=="known_train"
    with pytest.raises(FileNotFoundError):load_prepared(path,"progressive_train")


def test_progressive_keeps_u_masked_and_checks_hash(tmp_path):
    path=make_inputs(tmp_path)
    result=load_prepared(path)
    assert result.train.observed_labels==(0,1,-1)
    p=tmp_path/"progressive_train.json";p.write_bytes(p.read_bytes()+b" ")
    with pytest.raises(ValueError,match="hash mismatch"):load_prepared(path)


def test_reject_additional_hidden_label_field_even_if_file_hash_matches(tmp_path):
    path=make_inputs(tmp_path);manifest=json.loads(path.read_text())
    p=tmp_path/"progressive_train.json";value=json.loads(p.read_text());value["hidden_labels"]=[0,1,1]
    payload=json.dumps(value).encode();p.write_bytes(payload)
    manifest["files"]["progressive_train"]["sha256"]=hashlib.sha256(payload).hexdigest();path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="exactly"):load_prepared(path)


def test_reject_extra_test_input_manifest_role(tmp_path):
    path=make_inputs(tmp_path);m=json.loads(path.read_text());m["files"]["test"]={"path":"does-not-exist","sha256":""};path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="permitted"):load_prepared(path)


@pytest.mark.parametrize("line", ["A", "B"])
def test_prepare_masks_to_public_loader_contract(tmp_path, line):
    import importlib.util
    import pandas as pd
    script=Path(__file__).resolve().parents[2]/"scripts/prepare_masks.py"
    spec=importlib.util.spec_from_file_location("prepare_masks_fixture",script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    raw=tmp_path/"raw";ds=raw/"amazon_cg_or";ds.mkdir(parents=True)
    entries=[]
    for split,n in [("train",20),("valid",4)]:
        frame=pd.DataFrame({"sample_id":[split+str(i) for i in range(n)],
            "review_text":["invented fixture "+str(i) for i in range(n)],
            "label":[i%2 for i in range(n)],"dataset_protocol":["mixed_dedup_v1"]*n,
            "source_split":[split]*n,"product_id":["toy"]*n,"rating":[3]*n})
        file=ds/(split+".csv");frame.to_csv(file,index=False)
        entries.append({"file":"amazon_cg_or/"+file.name,"rows":n,"sha256":hashlib.sha256(file.read_bytes()).hexdigest()})
    meta=tmp_path/"source_manifest.json";meta.write_text(json.dumps({"inherited_preprocessing_protocol":"mixed_dedup_v1","split_entries":entries}))
    registry=Path(__file__).resolve().parents[2]/"manifests/protocol_registry.json"
    output=tmp_path/"prepared"
    module.prepare_views(raw,output,"amazon_cg_or",42,line,meta,registry)
    full=load_prepared(output/"prepared.json")
    known=load_prepared(output/"prepared.json","known_train")
    assert len(full.train)==20
    assert len(known.train)==(12 if line=="A" else 4)
    assert all(x in (0,1) for x in known.train.observed_labels)
    assert sum(x==-1 for x in full.train.observed_labels)==(8 if line=="A" else 16)
    assert full.mask["mask_sha256"]==known.mask["mask_sha256"]

import runpy
import numpy as np
import pandas as pd
import joblib
import pytest
from config.settings import ART, RF, NN, schema, DATA
from services.data_loader import dataset, select, result
from services.preprocessing import make_features, trip_input
from services.prediction_service import PRESETS, scores, classify, sensitivity
from views.dataset import export
from views.deep_learning import forward


@pytest.mark.parametrize("trip",[(0,1,"Monday","Classic"),(-1,0,"Monday","Electric"),
        (1441,1,"Wednesday","Classic"),(np.nan,1,"Tuesday","Electric"),(8,24,"Tuesday","Electric"),
        (7,2.5,"Tuesday","Electric"),(8,3,"Bad","Classic"),(6,1,"Friday","Other")])
def test_invalid(trip):
    with pytest.raises(ValueError):
        trip_input(*trip)


def test_exported_models():
    ref = runpy.run_path(str(ART/"predict.py"))
    raw = pd.concat([trip_input(*trip) for trip in PRESETS.values()]+[trip_input(1440,23,"Saturday","Classic")])
    features = ref["make_features"](raw)
    pd.testing.assert_frame_equal(features,make_features(raw))
    assert features.columns.tolist()==schema()["features"]
    np.testing.assert_allclose(scores(raw),ref["predict_scores"](raw),atol=1e-8)
    model = ref["keras"].models.load_model(ART/"deep.keras",compile=False)
    scaler = joblib.load(ART/"neural_scaler.joblib")
    expected = ref["neural_scores"](model,scaler.transform(features))
    np.testing.assert_allclose(scores(raw,NN),expected,atol=1e-6)
    values,_ = forward(next(iter(PRESETS.values())))
    assert [len(x) for x in values]==[8,64,32,16,1]
    assert np.isclose(values[-1][0],expected[0],atol=1e-6)
    trip = PRESETS["Weekend Leisure Ride"]
    np.testing.assert_allclose(sensitivity(trip).Shift,ref["explain_trip"](trip_input(*trip)).change,atol=1e-8)
    assert classify(.5)=="Member"


@pytest.mark.skipif(not DATA.exists(), reason="Requires local trip CSV")
def test_split_and_exports():
    d = dataset()
    assert [len(d.raw),len(d.clean),len(d.development),len(d.test)] == [1500000,1497731,998424,499188]
    assert d.facts.ended_at.iloc[d.development].max()<d.facts.started_at.iloc[d.test].min()
    idx = select(d,"Development","June","Sunday","Electric","Member",(10,35),(8,12))
    f = d.facts.iloc[idx]
    assert len(f) and (f.member.eq(1)&f.electric.eq(1)&f.month.eq(6)&f.weekday.eq(6)&f.minutes.between(10,35)&f.hour.between(8,12)).all()
    assert len(export(d.raw,idx,["ride_id"]).splitlines())==len(idx)+1
    assert result("confusion_matrix").values.sum()==len(d.test)
    assert result("validation",False).iloc[0].model=="Forest"


def test_missing(monkeypatch,tmp_path):
    import services.data_loader as data
    import services.prediction_service as inference
    monkeypatch.setattr(data,"DATA",tmp_path/"absent.csv")
    with pytest.raises(FileNotFoundError):
        data.dataset()
    assert result("august_metrics").shape==(2,6)
    assert 0 <= scores(trip_input(4,9,"Friday","Classic"))[0] <= 1
    monkeypatch.setattr(inference,"ART",tmp_path)
    with pytest.raises(FileNotFoundError):
        inference.load(RF)


@pytest.mark.skipif(not DATA.exists(), reason="Requires local trip CSV")
def test_frozen_august_holdout():
    from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score
    d = dataset()
    test = d.facts.iloc[d.test]
    score = scores(test)
    prediction = score >= schema()["threshold"]
    cm = confusion_matrix(test.member, prediction)
    np.testing.assert_array_equal(cm, result("confusion_matrix").values)
    actual = result("august_metrics").loc["Selected model"]
    assert np.isclose(roc_auc_score(test.member,score),actual.auc,atol=1e-7)
    assert np.isclose(f1_score(test.member,prediction,average="macro"),actual.macro_f1)
    assert np.isclose((prediction == test.member).mean(),actual.accuracy)

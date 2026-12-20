import pytest
from config.settings import DATA
from streamlit.testing.v1 import AppTest


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file("app.py",default_timeout=240).run()


def check(app):
    assert not app.exception
    assert not app.error, [e.value for e in app.error]


def click(app,label):
    next(button for button in app.button if button.label==label).click().run()
    check(app)


@pytest.mark.parametrize("i",range(10))
def test_pages(app,i):
    app.button(key=f"nav{i}").click().run()
    check(app)
    assert app.session_state.page==i
    assert app.markdown


def test_predictions(app):
    click(app,"AI Prediction")
    click(app,"Morning Commute")
    click(app,"Predict Rider Type")
    assert app.session_state.last[0][1]==8
    click(app,"Compare Both Models")
    assert len(app.session_state.last[1])==2
    click(app,"Save Prediction to Session History")
    assert len(app.session_state.history)==2
    assert len(app.get("download_button"))>=3
    click(app,"Clear Prediction History")
    assert not app.session_state.history
    click(app,"Reset Inputs")
    click(app,"Deep Learning")
    click(app,"Run Neural Network")
    assert len(app.session_state.forward[1])==5


def test_presentation(app):
    app.toggle(key="present").set_value(True).run()
    check(app)
    click(app,"Explore Demo")
    assert app.session_state.last[0][0]==35
    click(app,"Next")
    assert app.session_state.page==6
    click(app,"Previous")
    assert app.session_state.page==1
    app.toggle(key="present").set_value(False).run()
    check(app)


@pytest.mark.parametrize("name,choices",[
    ("Data Analytics",["Duration","Activity","Relationships"]),
    ("Model Comparison",["Tuning","Cross-validation","Efficiency"]),
    ("Dataset Explorer",["Cleaned Dataset","Feature Engineering","Data Quality","Statistical Summary"])])
def test_sections(app,name,choices):
    if not DATA.exists() and name != "Model Comparison":
        pytest.skip("Requires local trip CSV")
    click(app,name)
    for choice in choices:
        app.button_group[0].set_value(choice).run()
        check(app)
        assert app.button_group[0].value == choice


@pytest.mark.skipif(not DATA.exists(), reason="Requires local trip CSV")
def test_map(app):
    click(app,"Geographic Intelligence")
    for layer in ["Density","Points","Offline"]:
        app.radio[1].set_value(layer).run()
        check(app)


@pytest.mark.skipif(not DATA.exists(), reason="Requires local trip CSV")
def test_filters_and_download(app):
    click(app,"Data Analytics")
    app.selectbox(key="eda_filterday").select("Monday").run()
    check(app)
    click(app,"Reset Filters")
    assert app.selectbox(key="eda_filterday").value=="All"
    click(app,"Dataset Explorer")
    app.text_input(key="rawquery").set_value("1C08C696488C7687").run()
    check(app)
    click(app,"Prepare filtered CSV")
    assert app.get("download_button")


def test_without_csv(monkeypatch,tmp_path):
    import services.data_loader as data
    import views.overview as overview
    monkeypatch.setattr(data,"DATA",tmp_path/"missing.csv")
    monkeypatch.setattr(overview,"DATA",data.DATA)
    offline = AppTest.from_file("app.py",default_timeout=120).run()
    assert offline.warning
    check(offline)
    assert len(offline.get("plotly_chart")) >= 4
    click(offline,"AI Prediction")
    click(offline,"Predict Rider Type")
    assert offline.session_state.last
    click(offline,"Model Evaluation")
    assert offline.get("plotly_chart")

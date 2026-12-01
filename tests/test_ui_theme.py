import math

import pandas as pd
import plotly.graph_objects as go

from ui import theme


def test_result_table_keeps_all_rows_and_small_values(monkeypatch):
    rendered = []
    monkeypatch.setattr(theme.st, "markdown", lambda value, **kwargs: rendered.append(value))
    data = pd.DataFrame({"Tag": [f"tag-{i}" for i in range(55)], "Score": [1e-8] * 55})
    data.loc[0, "Tag"] = "<script>"

    theme.render_table(data, title="Results", max_rows=50)

    assert "55 rows" in rendered[0]
    assert "tag-54" in rendered[0]
    assert "1e-08" in rendered[0]
    assert "&lt;script&gt;" in rendered[0]


def test_bar_chart_preserves_missing_values_and_numeric_column_names(monkeypatch):
    charts = []
    monkeypatch.setattr(theme, "render_plotly", lambda fig, **kwargs: charts.append(fig))
    theme.bar_chart(pd.DataFrame({1: [0.2, float("nan")]}, index=["FGSM", "PGD"]))

    assert list(charts[0].data[0].x) == ["FGSM", "PGD"]
    assert charts[0].data[0].y[0] == 0.2
    assert math.isnan(charts[0].data[0].y[1])


def test_line_chart_preserves_numeric_index(monkeypatch):
    charts = []
    monkeypatch.setattr(theme, "render_plotly", lambda fig, **kwargs: charts.append(fig))
    theme.line_chart(pd.DataFrame({"Loss": [1.0, 2.0, 3.0]}, index=[0.0, 0.1, 0.8]))

    assert list(charts[0].data[0].x) == [0.0, 0.1, 0.8]


def test_styling_a_titled_plotly_figure():
    theme._register_chart_themes()
    figure = go.Figure(go.Bar(x=["PGD"], y=[0.5]))
    figure.update_layout(title="Attack success")

    styled = theme.style_figure(figure)

    assert styled.layout.title.text == "Attack success"
    assert 0 <= styled.layout.title.y <= 1

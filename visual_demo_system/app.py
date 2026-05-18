from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visual_demo_system.chapter3_adapter.score_formatter import format_node_score_table
from visual_demo_system.chapter4_adapter.prediction_formatter import format_prediction_table
from visual_demo_system.pipeline import DemoPipeline
from visual_demo_system.visualization.graph_viz import build_graph_figure
from visual_demo_system.visualization.prediction_viz import build_prediction_figure
from visual_demo_system.visualization.score_viz import build_score_bar
from visual_demo_system.visualization.timeline_viz import build_history_timeline


CONFIG_PATH = APP_ROOT / "configs" / "demo_config.yaml"


@st.cache_resource(show_spinner=False)
def get_pipeline() -> DemoPipeline:
    return DemoPipeline(CONFIG_PATH)


def format_mode_label(mode: str, stage: str) -> str:
    if stage == "chapter3":
        mapping = {
            "real_code_repo_checkpoint": "real_thegral_checkpoint",
            "demo_fallback": "demo_fallback",
        }
        return mapping.get(mode, mode)
    if stage == "chapter4":
        mapping = {
            "real_stnh_checkpoint": "real_stnh_checkpoint",
            "demo_fallback": "demo_fallback",
        }
        return mapping.get(mode, mode)
    return mode


def main():
    st.set_page_config(page_title="产业链风险因素异常识别与预测可视化系统", layout="wide")
    pipeline = get_pipeline()
    defaults = pipeline.config["defaults"]

    st.title("产业链风险因素时序数据异常识别与预测可视化系统")
    st.caption("基于异常识别模型与异常预测模型串联的流程演示")

    with st.sidebar:
        st.header("控制栏")
        dataset_name = st.selectbox("数据集选择", pipeline.list_datasets(), index=pipeline.list_datasets().index(defaults["dataset"]))
        split = st.selectbox("数据划分", ["train", "val", "test"], index=["train", "val", "test"].index(defaults["split"]))
        use_default_params = st.checkbox("使用项目默认参数", value=defaults["use_project_default_params"])
        if use_default_params:
            look_window = int(defaults["look_window"])
            stride_window = int(defaults["stride_window"])
        else:
            look_window = st.slider("窗口长度", min_value=4, max_value=24, value=int(defaults["look_window"]), step=1)
            stride_window = st.slider("窗口步长", min_value=1, max_value=12, value=int(defaults["stride_window"]), step=1)
        chapter3_mode = st.selectbox("第三章模式", ["auto", "real", "demo"], index=["auto", "real", "demo"].index(defaults["chapter3_mode"]))
        chapter4_mode = st.selectbox("第四章模式", ["auto", "real", "demo"], index=["auto", "real", "demo"].index(defaults["chapter4_mode"]))
        topk = st.slider("Top-K 节点", min_value=5, max_value=20, value=int(defaults["topk"]), step=1)
        prediction_steps = st.slider("预测步长", min_value=1, max_value=6, value=int(defaults["prediction_steps"]), step=1)
        window_index = st.number_input("起始窗口索引", min_value=0, value=0, step=1)
        run = st.button("运行流程", type="primary")

    st.markdown("`数据输入 → 时间窗口划分 → 图构建 → 第三章异常识别 → 第四章异常预测 → 结果解释`")

    if not run:
        st.info("在左侧选择参数后点击“运行流程”开始演示。")
        return

    with st.spinner("正在执行第三章与第四章演示流程..."):
        result = pipeline.run(
            dataset_name=dataset_name,
            split=split,
            window_index=int(window_index),
            look_window=look_window,
            stride_window=stride_window,
            topk=topk,
            prediction_steps=prediction_steps,
            chapter3_mode="demo" if chapter3_mode == "demo" else chapter3_mode,
            chapter4_mode="demo" if chapter4_mode == "demo" else chapter4_mode,
            quick_test=False,
        )

    dataset_summary = result["dataset_summary"]
    window_summary = result["window_summary"]
    chapter3 = result["chapter3"]
    chapter4 = result["chapter4"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("数据集", dataset_summary["name"])
    col2.metric("风险因素数量", dataset_summary["num_features"])
    col3.metric("当前窗口长度", window_summary["window_length"])
    col4.metric("运行耗时", f"{result['runtime_seconds']:.2f}s")

    with st.expander("数据集基本信息", expanded=True):
        st.json(dataset_summary)

    chapter3_mode_label = format_mode_label(chapter3["mode"], "chapter3")
    chapter4_mode_label = format_mode_label(chapter4["mode"], "chapter4")

    mode_col1, mode_col2 = st.columns(2)
    mode_col1.info(f"第三章模式: `{chapter3_mode_label}`\n\n{chapter3['mode_detail']}")
    mode_col2.info(f"第四章模式: `{chapter4_mode_label}`\n\n{chapter4['mode_detail']}")

    st.subheader("时间窗口信息")
    st.json(window_summary)
    st.plotly_chart(build_history_timeline(result["history_mean_scores"], chapter3["window_index"]), use_container_width=True)

    st.subheader("时间窗口图结构")
    st.plotly_chart(build_graph_figure(result["graph"]), use_container_width=True)

    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader("第三章异常识别结果")
        st.plotly_chart(build_score_bar(chapter3["top_nodes"], chapter3["threshold"]), use_container_width=True)
    with right:
        st.subheader("Top-K 异常节点")
        st.dataframe(format_node_score_table(chapter3["top_nodes"]), use_container_width=True, hide_index=True)

    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader("第四章异常演化预测")
        st.plotly_chart(
            build_prediction_figure(result["history_mean_scores"], chapter4["overall_future"]),
            use_container_width=True,
        )
    with right:
        st.subheader("未来高风险节点")
        st.dataframe(format_prediction_table(chapter4["predicted_nodes"]), use_container_width=True, hide_index=True)

    st.subheader("结果解释")
    st.write(chapter4["explanation"])

    st.subheader("运行日志")
    st.code(
        "\n".join(
            [
                f"Dataset: {dataset_summary['name']}",
                f"Window: {window_summary['window_id']} [{window_summary['start_idx']}-{window_summary['end_idx']}]",
                f"Chapter3 mode: {chapter3_mode_label}",
                f"Chapter4 mode: {chapter4_mode_label}",
                f"Artifact dir: {result.get('artifact_dir', 'not saved')}",
            ]
        )
    )


if __name__ == "__main__":
    main()

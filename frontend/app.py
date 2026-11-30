from dataclasses import dataclass

import streamlit as st
from dotenv import load_dotenv

from distillai.agents.pipeline import DistillPipeline
from distillai.agents.rag import GroundedRAGAgent
from distillai.config import AppConfig
from distillai.evaluation.suite import EvalSuite
from distillai.ingestion.fetcher import FeedIngestor
from distillai.llm.factory import LLMFactory
from distillai.storage.repository import DistillRepository
from frontend.components.sidebar import render_sidebar
from frontend.views.feeds import render_feeds_view
from frontend.views.settings import render_settings_view
from frontend.views.sources import render_sources_view
from frontend.views.topics import render_topics_view

load_dotenv()
st.set_page_config(page_title="DistillAI", page_icon="⚡", layout="wide")


@dataclass
class AppServices:
    config: AppConfig
    repo: DistillRepository
    llm: LLMFactory
    ingestor: FeedIngestor
    pipeline: DistillPipeline
    rag: GroundedRAGAgent
    eval_suite: EvalSuite


@st.cache_resource
def init_services() -> AppServices:
    config = AppConfig()
    repo = DistillRepository(config)
    llm = LLMFactory(config)
    ingestor = FeedIngestor(repo)
    pipeline = DistillPipeline(repo, llm)
    rag = GroundedRAGAgent(repo, llm)
    eval_suite = EvalSuite(pipeline, llm, config)
    return AppServices(
        config=config,
        repo=repo,
        llm=llm,
        ingestor=ingestor,
        pipeline=pipeline,
        rag=rag,
        eval_suite=eval_suite,
    )


services = init_services()
cfg = services.repo.sqlite.get_user_settings()
provider = render_sidebar(services, cfg)

active_tab = st.radio(
    "Main Navigation",
    ["🔥 Feeds", "🗂️ Topics", "📡 Sources", "⚙️ Settings"],
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()

if active_tab == "🔥 Feeds":
    render_feeds_view(services, cfg, provider)
elif active_tab == "🗂️ Topics":
    render_topics_view(services, cfg, provider)
elif active_tab == "📡 Sources":
    render_sources_view(services)
elif active_tab == "⚙️ Settings":
    render_settings_view(services, cfg, provider)

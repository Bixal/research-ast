from __future__ import annotations

from research_ast.agents.databricks import DatabricksAgent
from research_ast.agents.aws import AWSAgent
from research_ast.core.config import Settings


def test_databricks_pick_primary_category_mapping_and_fallback():
    class DummyLLM:
        def chat(self, *a, **k):
            return ""

    a = DatabricksAgent(Settings(), days=30, llm=DummyLLM())
    # Prefer specific category over 'product'
    assert a._pick_primary_category(["product", "aibi"], title="", text="") == "AI/BI"
    # Fallback heuristics from text
    assert a._pick_primary_category([], title="X", text="Delta Sharing is available") == "Delta Sharing"


def test_aws_normalize_service_slug_and_pick_category():
    class DummyLLM:
        def chat(self, *a, **k):
            return ""

    a = AWSAgent(Settings(), days=30, llm=DummyLLM())
    # Normalize slug casing/acronyms
    assert a._normalize_service_slug("amazon-ec2") == "Amazon EC2"
    assert a._normalize_service_slug("cloudfront") == "CloudFront"

    # Prefer general:products service category
    cats = ["general:products/amazon-ec2", "marketing:marchitecture/analytics"]
    assert a._pick_primary_category(cats, title="", text="") == "Amazon EC2"
    # Fallback to marketing domain mapping
    cats2 = ["marketing:marchitecture/machine-learning"]
    assert a._pick_primary_category(cats2, title="", text="") == "Machine Learning"

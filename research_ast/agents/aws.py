"""AWS What's New agent (RSS feed).

Parses the AWS Recent Announcements RSS feed and collects items within a
rolling window (default 30 days). Fetches each item page, extracts text, and
groups updates by (date, primary category) for CSV summarization.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET
import html
import re
import time

from ..core.config import Settings
from ..core.llm import OllamaLLM
from ..core.types import SourceDoc
from ..summarize.format import changes_table_grouped_csv, single_change_row_csv
from ..web.fetch import fetch_page
from ..web.extract import clean_html_to_text
from .base import Agent


_FEED_URL = "https://aws.amazon.com/about-aws/whats-new/recent/feed/"


class AWSAgent(Agent):
    """Collect AWS Recent Announcements via RSS and summarize changes.

    Args:
        settings (Settings): Runtime settings for networking and LLM.
        days (int): Rolling time window in days (default 30).
        llm (OllamaLLM | None): Optional LLM instance; one is created from settings if omitted.
    """

    def __init__(self, settings: Settings, days: int = 30, llm: OllamaLLM | None = None) -> None:
        super().__init__(settings=settings, llm=llm)
        self.days = max(1, int(days))
        self._feed_cache: dict[str, dict[str, object]] = {}

    def plan_queries(self, goal: str, k: int) -> List[str]:  # type: ignore[override]
        return [f"aws-whats-new-last-{self.days}-days"]

    def search(self, query: str, limit: int) -> List[Tuple[str, str]]:  # type: ignore[override]
        return self._load_feed()[:limit]

    def fetch(self, url: str) -> str | None:  # type: ignore[override]
        html_text: str | None
        try:
            html_text = fetch_page(url)
        except Exception:
            html_text = None
        if not html_text:
            meta = self._feed_cache.get(url)
            if meta:
                title = str(meta.get("title", ""))
                date_s = str(meta.get("date", ""))
                desc = html.unescape(str(meta.get("description", "")))
                return f"<html><body><h1>{title}</h1><p>Date: {date_s}</p><div>{desc}</div></body></html>"
        return html_text

    def extract(self, html_or_text: str) -> str:  # type: ignore[override]
        return clean_html_to_text(html_or_text)

    # Internal helpers
    def _fetch_xml(self, url: str) -> str | None:
        try:
            import httpx  # local import
            from ..core.config import get_settings

            s = get_settings()
            headers = {"User-Agent": s.user_agent}
            with httpx.Client(
                follow_redirects=True, timeout=s.request_timeout_s, headers=headers
            ) as client:
                resp = client.get(url)
                time.sleep(s.rate_limit_sleep_s)
                resp.raise_for_status()
                return resp.text
        except Exception:
            return None

    def _load_feed(self) -> List[Tuple[str, str]]:
        end = date.today()
        start = end - timedelta(days=self.days)

        xml = self._fetch_xml(_FEED_URL)
        if not xml:
            return []
        try:
            root = ET.fromstring(xml)
        except Exception:
            return []

        items: list[tuple[str, str, date, str, list[str]]] = []
        for item in root.findall(".//item"):
            title_el = item.find("title")
            link_el = item.find("link")
            pub_el = item.find("pubDate")
            desc_el = item.find("description")
            cat_els = item.findall("category")

            title = (title_el.text or "").strip() if title_el is not None else ""
            link = (link_el.text or "").strip() if link_el is not None else ""
            pub_raw = (pub_el.text or "").strip() if pub_el is not None else ""
            desc = (desc_el.text or "").strip() if desc_el is not None else ""

            # Categories may be multiple elements or a single comma-separated element
            cats: list[str] = []
            for c in cat_els:
                txt = (c.text or "").strip()
                if not txt:
                    continue
                parts = [p.strip() for p in txt.split(",") if p.strip()]
                cats.extend(parts)

            if not title or not link:
                continue

            d: date | None = None
            try:
                dt_full = parsedate_to_datetime(pub_raw)
                if dt_full is not None:
                    d = dt_full.date()
            except Exception:
                d = None

            if d is not None and d < start:
                continue

            items.append((title, link, d or end, desc, cats))

        # Sort newest first
        items.sort(key=lambda x: x[2], reverse=True)

        out: list[Tuple[str, str]] = []
        for title, link, d, desc, cats in items:
            self._feed_cache[link] = {
                "title": title,
                "date": d.isoformat(),
                "description": desc,
                "categories": cats,
            }
            out.append((title, link))
        return out

    def _normalize_service_slug(self, slug: str) -> str:
        # Convert hyphenated service slug to readable name with common acronym fixes
        name = slug.replace("-", " ").strip().title()
        # Fix common acronyms and brands
        fixes = {
            "Aws": "AWS",
            "Ec2": "EC2",
            "S3": "S3",
            "Iam": "IAM",
            "Vpc": "VPC",
            "Eks": "EKS",
            "Ecs": "ECS",
            "Emr": "EMR",
            "Rds": "RDS",
            "Kms": "KMS",
            "Sqs": "SQS",
            "Sns": "SNS",
            "Glue": "Glue",
            "Aurora": "Aurora",
            "Cloudfront": "CloudFront",
            "Cloudwatch": "CloudWatch",
            "Opensearch": "OpenSearch",
            "Sql": "SQL",
            "Ipv6": "IPv6",
            "Ipv4": "IPv4",
            "Tls": "TLS",
        }
        for k, v in fixes.items():
            name = re.sub(rf"\b{k}\b", v, name)
        return name

    def _pick_primary_category(self, cats: List[str], title: str, text: str) -> str:
        # Prefer general:products/<service>
        for c in cats:
            if c.lower().startswith("general:products/"):
                slug = c.split("/", 1)[-1]
                return self._normalize_service_slug(slug)

        # Then prefer marketing:marchitecture/<domain>
        domain_map = {
            "networking-and-content-delivery": "Networking & Content Delivery",
            "security-identity-and-compliance": "Security, Identity & Compliance",
            "databases": "Databases",
            "compute": "Compute",
            "containers": "Containers",
            "serverless": "Serverless",
            "analytics": "Analytics",
            "management-and-governance": "Management & Governance",
            "media-services": "Media Services",
            "application-integration": "Application Integration",
            "developer-tools": "Developer Tools",
            "machine-learning": "Machine Learning",
            "storage": "Storage",
            "migration-and-transfer": "Migration & Transfer",
            "game-tech": "Game Tech",
            "end-user-computing": "End User Computing",
        }
        for c in cats:
            if c.lower().startswith("marketing:marchitecture/"):
                key = c.split("/", 1)[-1].lower()
                return domain_map.get(key, key.title())

        # Fallback heuristics from title/text
        s = f"{title}\n{text}".lower()
        if "aurora" in s:
            return "Amazon Aurora"
        if "cloudfront" in s:
            return "Amazon CloudFront"
        if re.search(r"\brds\b", s):
            return "Amazon RDS"
        if "guardduty" in s:
            return "Amazon GuardDuty"
        if "ec2" in s:
            return "Amazon EC2"
        if "s3" in s:
            return "Amazon S3"
        return "AWS"

    def _group_sources(self, sources: List[SourceDoc]) -> List[dict]:
        groups: dict[tuple[str, str], list[SourceDoc]] = {}
        for doc in sources:
            meta = self._feed_cache.get(doc.url) or {}
            date_iso = str(meta.get("date", ""))
            cats = list(meta.get("categories", []) or [])  # type: ignore[arg-type]
            category = self._pick_primary_category([str(c) for c in cats], doc.title, doc.text)
            key = (date_iso, category)
            groups.setdefault(key, []).append(doc)

        out: list[dict] = []
        def _sort_key(k: tuple[str, str]):
            return (k[0], k[1])
        for (date_iso, category) in sorted(groups.keys(), key=_sort_key, reverse=True):
            items = []
            for d in groups[(date_iso, category)]:
                items.append(
                    {
                        "index": d.index,
                        "title": d.title,
                        "url": d.url,
                        "snippet": d.text[:1000],
                    }
                )
            out.append({"date": date_iso, "category": category, "items": items})
        return out

    def _is_relevant(self, *, cats: List[str], title: str, desc: str) -> bool:
        """Filter to items matching analytics/ML focus (Bedrock, SageMaker, etc.)."""
        # Allowed service slugs under general:products
        allowed_services = {
            "amazon-bedrock",
            "amazon-sagemaker",
            "amazon-athena",
            "amazon-redshift",
            "amazon-quicksight",
            "aws-glue",
            "amazon-emr",
            "amazon-kinesis",
            "aws-lake-formation",
        }
        # Allowed marketing domains
        allowed_domains = {"analytics", "machine-learning"}

        # Category-based allow
        for c in cats:
            c_low = c.lower()
            if c_low.startswith("general:products/"):
                if c_low.split("/", 1)[-1] in allowed_services:
                    return True
            if c_low.startswith("marketing:marchitecture/"):
                if c_low.split("/", 1)[-1] in allowed_domains:
                    return True

        # Keyword-based allow (title/desc)
        text = f"{title}\n{desc}".lower()
        keywords = [
            "bedrock",
            "sagemaker",
            "athena",
            "redshift",
            "quicksight",
            "glue",
            "emr",
            "kinesis",
            "lake formation",
            "lake-formation",
            "analytics",
        ]
        return any(k in text for k in keywords)

    def run(self, goal: str, logger: Callable[[str], None] | None = None) -> str:  # type: ignore[override]
        from ..core.config import set_runtime_settings

        set_runtime_settings(self.settings)
        log = logger or (lambda msg: None)

        # Load feed and pre-filter by categories/keywords to reduce LLM load
        end = date.today()
        pairs = self._load_feed()
        log(f"Collected {len(pairs)} feed items in {self.days}-day window (pre-filtering)")

        # Build CSV incrementally, processing relevant items one-by-one
        lines: List[str] = ["Date,Services,Description,Impact,URL"]
        total = len(pairs)
        kept = 0
        for idx, (title, url) in enumerate(pairs, start=1):
            meta = self._feed_cache.get(url) or {}
            date_iso = str(meta.get("date", ""))
            cats = list(meta.get("categories", []) or [])  # type: ignore[arg-type]
            desc_html = str(meta.get("description", ""))

            if not self._is_relevant(cats=cats, title=title, desc=desc_html):
                continue

            log(f"[{idx}/{total}] Relevant: {title}")
            try:
                raw = self.fetch(url)
            except Exception:
                raw = None
            if not raw:
                continue
            text = self.extract(raw)
            if not text:
                continue

            service = self._pick_primary_category([str(c) for c in cats], title, text)
            row = single_change_row_csv(
                self.llm,
                date=date_iso,
                service=service,
                title=title,
                url=url,
                snippet=text[:1600],
            )
            # Ensure single-line row
            row = row.replace("\n", " ").strip()
            lines.append(row)
            kept += 1

        if kept == 0:
            log("No relevant items matched the focus filters.")
        return "\n".join(lines)

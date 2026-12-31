from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from backend.paper_loader import load_arxiv


@patch("backend.paper_loader.PyMuPDFLoader")
@patch("backend.paper_loader.requests.get")
def test_arxiv_title_uses_verified_requests_and_reuses_metadata(get, loader):
    feed = b"""<feed xmlns="http://www.w3.org/2005/Atom">
        <entry>
            <id>http://arxiv.org/abs/2303.16634v3</id>
            <title>Research &amp; Evaluation</title>
        </entry>
    </feed>"""
    get.side_effect = [Mock(content=feed), Mock(content=b"pdf")]
    loader.return_value.load.return_value = [Document(page_content="Example")]

    chunks = load_arxiv("Research & Evaluation")

    assert chunks[0].metadata["title"] == "Research & Evaluation"
    lookup, download = get.call_args_list
    assert lookup.kwargs["params"]["search_query"] == 'ti:"Research & Evaluation"'
    assert download.args[0] == "https://arxiv.org/pdf/2303.16634"
    for call in (lookup, download):
        assert call.args[0].startswith("https://")
        assert call.kwargs.get("verify", True)


@patch("backend.paper_loader.requests.get")
def test_arxiv_no_results_skips_pdf_download(get):
    get.return_value.content = b"<feed/>"
    with pytest.raises(ValueError, match="No arXiv paper found"):
        load_arxiv("Missing title")
    get.assert_called_once()

import os

os.environ["VLLM_BASE_URL"] = "http://localhost:11421/v1"
os.environ["VLLM_API_KEY"] = "EMPTY"

from gfmrag import GFMRetriever
from gfmrag.graph_index_construction.ner_model import LLMNERModel
from gfmrag.graph_index_construction.openie_model import LLMOPENIEModel
from gfmrag.graph_index_construction.entity_linking_model import ColbertELModel
from gfmrag.graph_index_construction.graph_constructors import KGConstructor
from gfmrag.text_emb_models import Qwen3TextEmbModel

from gfmrag.graph_index_construction.entity_linking_model import DPRELModel
if __name__ == '__main__':          # ← 必须有这个
    ner_model = LLMNERModel(
        llm_api="vllm",
        model_name="Qwen3-8B",
        max_tokens=1024,
        use_json_mode=False,
    )

    openie_model = LLMOPENIEModel(
        llm_api="vllm",
        model_name="Qwen3-8B",
        max_ner_tokens=1024,
        max_triples_tokens=4096,
        use_json_mode=False,
    )

    el_model = DPRELModel(
     model_name="/home/data03/JS/model_dir/Qwen/Qwen3-Embedding-4B",  # 或者你本地的 embedding 模型
     root="tmp",
  )

    text_emb_model = Qwen3TextEmbModel(
        text_emb_model_name="/home/data03/JS/model_dir/Qwen/Qwen3-Embedding-4B",
        normalize=True,

        batch_size=32,
        query_instruct="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        passage_instruct=None,
        truncate_dim=1024,
    )

    graph_constructor = KGConstructor(
        open_ie_model=openie_model,
        el_model=el_model,
        num_processes=1,
        cosine_sim_edges=False,
        threshold=0.8,

    )

    retriever = GFMRetriever.from_index(
        data_dir="./data",
        data_name="toy_raw",
        model_path="rmanluo/G-reasoner-34M",
        ner_model=ner_model,
        el_model=el_model,
        graph_constructor=graph_constructor,
        text_emb_model=text_emb_model,
        force_reindex=True,
    )

    results = retriever.retrieve("Who is the president of France?", top_k=1)
    for doc in results["document"]:
        print(f"[{doc['score']:.4f}] {doc['id']}")

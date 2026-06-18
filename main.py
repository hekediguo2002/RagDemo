"""Run the console QA loop for the local resume RAG demo."""

from __future__ import annotations

from rag.qa import ResumeQA


def main() -> None:
    print("Resume RAG Started")
    try:
        qa = ResumeQA()
    except Exception as exc:
        print(f"启动失败: {exc}")
        print("请先确认已执行 python updateknowledge.py，并且 Ollama 正在运行。")
        return

    print("请输入问题：")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Bye.")
            break
        try:
            print(qa.ask(question))
        except Exception as exc:
            print(f"问答失败: {exc}")


if __name__ == "__main__":
    main()

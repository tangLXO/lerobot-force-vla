# How to contribute to 🤗 LeRobot

Everyone is welcome to contribute, and we value everybody's contribution. Code is not the only way to help the community. Answering questions, helping others, reaching out, and improving the documentation are immensely valuable.

Whichever way you choose to contribute, please be mindful to respect our [code of conduct](https://github.com/huggingface/lerobot/blob/main/CODE_OF_CONDUCT.md) and our [AI policy](https://github.com/huggingface/lerobot/blob/main/AI_POLICY.md).

## Ways to Contribute

You can contribute in many ways:

- **Fixing issues:** Resolve bugs or improve existing code.
- **New features:** Develop new features.
- **Extend:** Implement new models/policies, robots, or simulation environments and upload datasets to the Hugging Face Hub.
- **Documentation:** Improve examples, guides, and docstrings.
- **Feedback:** Submit tickets related to bugs or desired new features.

If you are unsure where to start, join our [Discord Channel](https://discord.gg/q8Dzzpym3f).

## Development Setup

To contribute code, you need to set up a development environment.

### 1. Fork and Clone

Fork the repository on GitHub, then clone your fork:

```bash
git clone https://github.com/<your-handle>/lerobot.git
cd lerobot
git remote add upstream https://github.com/huggingface/lerobot.git
```

### 2. Environment Installation

Please follow our [Installation Guide](https://huggingface.co/docs/lerobot/installation) for the environment setup & installation from source.

## Running Tests & Quality Checks

### Code Style (Pre-commit)

Install `pre-commit` hooks to run checks automatically before you commit:

```bash
pre-commit install
```

To run checks manually on all files:

```bash
pre-commit run --all-files
```

### Docstrings

The API reference is generated from the docstrings in `src/lerobot/`. If you add or change anything public, follow the [docstring standard](https://huggingface.co/docs/lerobot/writing_docstrings) — the format is parsed by the renderer and checked in CI.

### Running Tests

We use `pytest`. First, ensure you have test artifacts by installing **git-lfs**:

```bash
git lfs install
git lfs pull
```

Run the full suite (this may require extras installed):

```bash
pytest -sv ./tests
```

Or run a specific test file during development:

```bash
pytest -sv tests/test_specific_feature.py
```

## Force-VLA 工作分支与交接

本节适用于本仓库的 Force-VLA 工作分支。科研路线、已确认决定和当前任务见[研究计划](RESEARCH_PLAN.md)。

- 按可独立审查的工作包新建 Codex 会话。文献研究、外部代码复现、算法开发、实验执行、独立审查和系统集成都可单独开会话。同一工作包可跨阶段在原会话继续，上下文过长时可交接给新会话。并行数量由依赖、资源和设备占用决定，无固定窗口数。
- 接手时核对本地分支、HEAD、worktree、未提交修改与远端关系。每个独立工作包使用自己的工作分支，并行工作各用独立 worktree。共同修改的文件约定一个整合人；同一工作包的修订和随机种子用任务或运行标识区分。
- 接收任务、固定正式运行版本、出现影响决定的中间结果、完成或中止时，按任务授权同步。正式运行前固定代码提交 A；结果提交 B 引用实际运行的 A。简要交代任务范围、配置、数据划分及指纹、权重来源、实际训练模块与更新数、预算与用时、曲线、独立试次数和停止原因。纯文档工作用一次普通提交即可。
- 推送到对应工作分支后核对远端 SHA，交接固定提交及关键文件链接、证据类别、结果可访问性和遗留问题。Git 收录源码、配置和必要的小型结果。大型权重、视频及原始数据保留在原位置，交接可共享的索引、哈希和访问方式。凭据和私人会话链接留在本地。稳定分支合并和真机操作各依单独授权。

## Submitting Issues & Pull Requests

Use the templates for required fields and examples.

- **Issues:** Follow the [ticket template](https://github.com/huggingface/lerobot/blob/main/.github/ISSUE_TEMPLATE/bug-report.yml).
- **Pull requests:** Rebase on `upstream/main`, use a descriptive branch (don't work on `main`), run `pre-commit` and tests locally, and follow the [PR template](https://github.com/huggingface/lerobot/blob/main/.github/PULL_REQUEST_TEMPLATE.md).

> [!IMPORTANT]
> Community Review Policy: To help scale our efforts and foster a collaborative environment, we ask contributors to review at least one other person's open PR before their own receives attention. This shared responsibility multiplies our review capacity and helps everyone's code get merged faster!

Once you have submitted your PR and completed a peer review, a member of the LeRobot team will review your contribution.

Thank you for contributing to LeRobot!

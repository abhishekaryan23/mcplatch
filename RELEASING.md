# Releasing MCPLatch

## One-time setup

1. In PyPI, open the project's [publishing settings](https://pypi.org/manage/project/mcplatch/settings/publishing/) and add a publisher for GitHub:

   | Field | Value |
   |---|---|
   | Owner | `abhishekaryan23` |
   | Repository name | `mcplatch` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

2. In the GitHub repository, open **Settings > Environments** and create `pypi`. Add yourself as a required reviewer, so nothing is published without your approval.

## Each release

1. Change the version in `pyproject.toml` and `mcplatch/__init__.py`, and merge it into `main`. PyPI never lets you use the same version twice.
2. On GitHub, create a release with the tag `v` plus that version, such as `v1.0.1`.
3. Approve the `pypi` step when GitHub asks.

The [release workflow](.github/workflows/release.yml) runs the tests, builds the package and publishes it. It uses PyPI's trusted publishing, so there is no token to store.

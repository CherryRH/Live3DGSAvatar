"""纯头训练命令：CLI 解析。"""

from __future__ import annotations

from live3dgsavatar.pipeline import args as args_parser


def parse_args(argv: list[str] | None = None):
    return args_parser.build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from ..pipeline.train_head import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

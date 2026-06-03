import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="参数配置")
    parser.add_argument("--epoch", type=int, default=1000, help="Number of max epochs.")
    parser.add_argument("--data", nargs="?", default="tiktok", help="yc, ks, zhihu")
    parser.add_argument("--data_dir", nargs="?", default="./data", help="数据集路径")
    parser.add_argument("--random_seed", type=int, default=345, help="random seed")
    parser.add_argument("--batch_size", type=int, default=1000, help="Batch size.")
    parser.add_argument(
        "--hidden_factor",
        type=int,
        default=64,
        help="Number of hidden factors, i.e., embedding size.",
    )
    parser.add_argument(
        "--text_dim", type=int, default=768, help="Number of item text features dims"
    )
    parser.add_argument(
        "--image_dim", type=int, default=128, help="Number of item image features dims"
    )
    parser.add_argument(
        "--timesteps", type=int, default=10, help="timesteps for diffusion"
    )
    parser.add_argument(
        "--beta_end", type=float, default=0.02, help="beta end of diffusion"
    )
    parser.add_argument(
        "--beta_start", type=float, default=0.0005, help="beta start of diffusion"
    )
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate.")
    parser.add_argument("--l2_decay", type=float, default=0, help="l2 loss reg coef.")
    parser.add_argument("--cuda", type=int, default=0, help="cuda device.")
    parser.add_argument("--w", type=float, default=2.0, help="dropout ")
    parser.add_argument("--p", type=float, default=0.1, help="dropout ")
    parser.add_argument(
        "--report_epoch", type=bool, default=True, help="report frequency"
    )
    parser.add_argument(
        "--diffuser_type", type=str, default="mlp1", help="type of diffuser."
    )
    parser.add_argument(
        "--optimizer", type=str, default="adam", help="type of optimizer."
    )
    parser.add_argument("--beta_sche", nargs="?", default="exp", help="")
    parser.add_argument(
        "--bpr_alpha", type=float, default=0.90, help="balance bprloss and diff loss"
    )
    parser.add_argument(
        "--reg_alpha", type=float, default=0.01, help="balance bprloss and diff loss"
    )
    parser.add_argument(
        "--n_layers", type=int, default=2, help="number of prediction layers"
    )
    parser.add_argument("--name", type=str, default="时间步", help="实验命名")
    parser.add_argument("--tstBat", type=int, default=1000, help="Batch size.")
    parser.add_argument("--tstEpoch", type=int, default=5, help="每多少个ep测试一次.")
    parser.add_argument("--flag_v", type=int, default=3, help="image引导方式.")
    parser.add_argument("--flag_t", type=int, default=0, help="text引导方式.")
    parser.add_argument("--node", type=int, default=20, help="u-u图的点数")
    return parser.parse_args()


args = parse_args()

# encoding: utf-8
"""fast-reid training/eval entry for MSFANet.  Run from fast-reid root:
   python projects/MSFANet/train_net.py --config-file projects/MSFANet/configs/msfanet_market_scratch.yml --num-gpus 1
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "projects/MSFANet")

import torch
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from fastreid.utils.checkpoint import Checkpointer
from fastreid.solver import optim as fr_optim

import msfanet  # noqa: F401  -> registers build_msfanet_*_backbone


class AMSGrad(torch.optim.Adam):
    """Adam with amsgrad=True (paper: 'AMSGrad is chosen for optimizing'). Use SOLVER.OPT: AMSGrad."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, **kw):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=True)


fr_optim.AMSGrad = AMSGrad


def setup(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)
    if args.eval_only:
        cfg.defrost()
        cfg.MODEL.BACKBONE.PRETRAIN = False
        model = DefaultTrainer.build_model(cfg)
        Checkpointer(model).load(cfg.MODEL.WEIGHTS)
        return DefaultTrainer.test(cfg, model)
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(main, args.num_gpus, num_machines=args.num_machines, machine_rank=args.machine_rank,
           dist_url=args.dist_url, args=(args,))

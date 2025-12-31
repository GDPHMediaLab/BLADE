import math
import os
import time
import torch
import torch.distributed as dist
import numpy as np
import pickle

from lib.utils.mod_from_moco import AverageMeter, ProgressMeter

from .base_trainer import BaseTrainer
import timm.optim

import lib.models as models

__all__ = ['SimMIM3DTrainer']

def preprocess_image(image: torch.Tensor) -> torch.Tensor:
    """Preprocess the image before logging it. If it is a batch of multiple images,
    it will create a grid image of them. In case of 3D, a single image is displayed
    with slices stacked vertically, while a batch of 3D images as a grid where each
    column is a different 3D image.
    Args:
        image (torch.Tensor): 2D or 3D image tensor.
    Returns:
        torch.Tensor: image ready for logging.
    """
    image = image.detach().cpu()
    # If 3D (BCDHW), concat the images vertically and horizontally.
    if image.ndim == 5:
        shape = image.shape
        # BCDHW -> BC(D*H)W. Combine slices of a 3D images vertically into a single 2D image.
        image = image.view(shape[0], shape[1], shape[2] * shape[3], shape[4])
        # BCDHW -> 1CDH(B*W). Concat images in the batch horizontally, and unsqueeze to add back the B dim.
        image = torch.cat([*image], dim=-1).unsqueeze(0)
    # If only one image in the batch, select it and return it. Same happens when the images are 3D as they
    # are combined into a single image. `make_grid` is called when a batch of multiple 2D image is provided.
    return image[0] if image.shape[0] == 1 else torchvision.utils.make_grid(image, nrow=8)

class SimMIM3DTrainer(BaseTrainer):
    r"""
    3D Masked Autoencoder Trainer
    """
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.model_name = args.model_name
        self.scaler = torch.cuda.amp.GradScaler()

    def build_model(self, pretrain=None, wrap=True):
        args = self.args
        if pretrain is None:
            pretrain = args.pretrain

        if self.model_name != 'Unknown' and self.model is None:
            args = self.args
            print(f"=> creating model {self.model_name}")
            self.model = getattr(models, self.model_name)(
                            encoder=getattr(models, args.enc_arch), 
                            decoder=getattr(models, args.dec_arch), 
                            args=args)
            if wrap:
                self.wrap_model()
            else:
                self.wrapped_model = self.model

        elif self.model_name == 'Unknown':
            raise ValueError("=> Model name is still unknown")
        else:
            raise ValueError("=> Model has been created. Do not create twice")

    def build_optimizer(self):
        assert(self.model is not None and self.wrapped_model is not None), \
                "Model is not created and wrapped yet. Please create model first."
        print("=> creating optimizer")
        args = self.args

        optim_params = self.get_parameter_groups()

        print(f"Changing learning rate to match batch size, lr *= batch_size / {args.get('pretrain_batch_size', 256)}: ", args.lr)
        args.lr = args.lr * args.batch_size / args.get("pretrain_batch_size", 256)

        if args.optimizer == 'lars':
            self.optimizer = timm.optim.LARS(optim_params, lr=args.lr, weight_decay=args.weight_decay, momentum=args.momentum)
        elif args.optimizer == 'adamw':
            self.optimizer = torch.optim.AdamW(optim_params, lr=args.lr, weight_decay=args.weight_decay)
        elif args.optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(optim_params, lr=args.lr, weight_decay=args.weight_decay, momentum=args.momentum)
        else:
            raise ValueError(f"Unsupported optimizer {args.optimizer}")
        
    def build_dataloader(self, **kwargs):
        if self.dataloader is None:
            print("=> creating train dataloader")
            args = self.args

            train_dataset = args.train_dataset_obj
            self.train_dataset = train_dataset

            if args.distributed:
                train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
            else:
                train_sampler = None

            self.dataloader = torch.utils.data.DataLoader(train_dataset, 
                                                          batch_size=self.batch_size, 
                                                          shuffle=(train_sampler is None),
                                                          num_workers=self.workers, 
                                                          pin_memory=True, 
                                                          sampler=train_sampler, 
                                                          drop_last=True)
            self.iters_per_epoch = len(self.dataloader)
        else:
            raise ValueError(f"Dataloader has been created. Do not create twice.")
        
    def run(self):
        args = self.args
        # Compute iterations when resuming
        niters = args.start_epoch * self.iters_per_epoch

        best_metric = torch.inf
        for epoch in range(args.start_epoch, args.epochs):
            if args.distributed:
                self.dataloader.sampler.set_epoch(epoch)
                torch.distributed.barrier()

            # train for one epoch
            loss = self.epoch_train(epoch, niters)

            # save checkpoint
            # torch.save(torch.cuda.get_rng_state_all(), f"rank-{args.rank}.pth")
            
            all_states = {}
            if args.multiprocessing_distributed:
                torch.distributed.barrier()

                # 获取当前rank的状态
                current_states = {
                    'rng_state': torch.get_rng_state(),
                    'cuda_rng_state': torch.cuda.get_rng_state_all(),
                    'numpy_rng_state': np.random.get_state(),
                }

                # 收集所有rank的状态
                world_size = dist.get_world_size()
                for rank in range(world_size):
                    # 序列化当前状态
                    if dist.get_rank() == rank:
                        states_tensor = pickle.dumps(current_states)
                        size_tensor = torch.tensor([len(states_tensor)], dtype=torch.long, device='cuda')
                    else:
                        size_tensor = torch.tensor([0], dtype=torch.long, device='cuda')
                    
                    # 广播size
                    dist.broadcast(size_tensor, rank)
                    
                    # 准备接收数据的tensor
                    if dist.get_rank() == rank:
                        states_tensor = torch.frombuffer(states_tensor, dtype=torch.uint8)
                        states_tensor = states_tensor.cuda()
                    else:
                        states_tensor = torch.zeros(size_tensor.item(), dtype=torch.uint8, device='cuda')
                    
                    # 广播实际数据
                    dist.broadcast(states_tensor, rank)

                    # 在rank 0上保存所有状态
                    if dist.get_rank() == 0:
                        states = pickle.loads(states_tensor.cpu().numpy().tobytes())
                        all_states[f'rank_{rank}'] = states

                torch.distributed.barrier()

            if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank == 0):
                if (epoch + 1) % args.save_freq == 0:
                    _checkpoint_dict = {
                        'epoch': epoch + 1,
                        'state_dict': self.model.state_dict(),
                        'optimizer': self.optimizer.state_dict(),
                        'scaler': self.scaler.state_dict(),
                    }
                    _checkpoint_dict['all_states'] = all_states

                    # 如果是分布式训练且使用 DistributedSampler，保存 sampler 的 epoch
                    if self.args.distributed and isinstance(self.dataloader.sampler, torch.utils.data.distributed.DistributedSampler):
                        _checkpoint_dict['sampler_epoch'] = epoch

                    self.save_checkpoint(
                        _checkpoint_dict, 
                        is_best=False, 
                        filename=f'{args.ckpt_dir}/checkpoint_{epoch:04d}.pth.tar'
                    )
                    if getattr(args, "save_best", False) and loss < best_metric:
                        best_metric = loss
                        self.save_checkpoint(
                            _checkpoint_dict, 
                            is_best=True, 
                            filename=f'{args.ckpt_dir}/best.pth.tar'
                        )

    def epoch_train(self, epoch, niters=-1):
        args = self.args
        train_loader = self.dataloader
        model = self.wrapped_model
        optimizer = self.optimizer
        scaler = self.scaler

        # meters
        batch_time = AverageMeter('Time', ':6.3f')
        data_time = AverageMeter('Data', ':6.3f')
        learning_rates = AverageMeter('LR', ':.4e')
        losses = AverageMeter('Loss', ':.4e')
        progress = ProgressMeter(
            len(train_loader),
            [batch_time, data_time, learning_rates, losses],
            prefix="Epoch: [{}]".format(epoch))

        # switch to train mode
        model.train()

        end = time.time()
        iters_per_epoch = len(train_loader)
        print("#" * 50)
        print("train_loader len:", len(train_loader))
        print("dataset len:", len(self.train_dataset))
        for i, image in enumerate(train_loader):
            if image.isnan().any():
                print("images nan detected")
                continue

            # measure data loading time
            data_time.update(time.time() - end)

            # adjust learning rate and momentum coefficient per iteration
            lr = adjust_learning_rate(optimizer, epoch + i / iters_per_epoch, args)
            learning_rates.update(lr)

            if args.gpu is not None:
                image = image.cuda(args.gpu, non_blocking=True)

            # compute output
            with torch.cuda.amp.autocast(True):
                loss = model(image, return_image=False)
                if loss.isnan().any():
                    print("loss nan detected")

            losses.update(loss.item(), image.size(0))
            if args.rank == 0 and args.get("use_tensorboard", False) and args.get("use_tensorboard", False):
                args.summary_writer.add_scalar("loss", loss.item(), epoch * iters_per_epoch + i)
                args.summary_writer.add_scalar("epoch", epoch, epoch * iters_per_epoch + i)
                if getattr(args, "log_image", False):
                    data = preprocess_image(image)
                    args.summary_writer.add_image("train_image", data, epoch * iters_per_epoch + i)

            # compute gradient and do SGD step
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)
                if args.rank == 0 and args.get("use_tensorboard", False):
                    args.summary_writer.add_text('info', progress.get_display(i), epoch * iters_per_epoch + i)

        return losses.avg

    def resume(self, resume_file=None):
        args = self.args
        if resume_file is None:
            resume_file = args.resume
        if os.path.isfile(resume_file):
            print("=> loading checkpoint '{}'".format(resume_file))
            if args.gpu is None:
                checkpoint = torch.load(resume_file)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(resume_file, map_location=loc)
            args.start_epoch = checkpoint['epoch']

            msg = self.model.load_state_dict(checkpoint['state_dict'])
            print(f'=> [state_dict] Loading messages: \n {msg}')

            if not args.get("test_only", False):
                # print("[optimizer] Before:", self.optimizer)
                msg = self.optimizer.load_state_dict(checkpoint['optimizer'])
                # print("[optimizer] After:", self.optimizer)
                print(f'=> [optimizer] Loading messages: \n {msg}')

            # print("[scaler] Before:", self.scaler.state_dict())   
            msg = self.scaler.load_state_dict(checkpoint['scaler']) 
            # print("[scaler] After:", self.scaler.state_dict())
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(resume_file, checkpoint['epoch']))
            
            # 恢复随机数状态
            if args.multiprocessing_distributed:
                msg = "↓" * 20 + "Restore Random States" + "↓" * 20
                print(msg)
                if 'all_states' in checkpoint:
                    all_states = checkpoint['all_states']
                    # 获取当前进程的全局rank
                    global_rank = args.rank
                    rank_key = f'rank_{global_rank}'
                    
                    if rank_key in all_states:
                        states = all_states[rank_key]
                        # 恢复Python RNG状态
                        torch.set_rng_state(states['rng_state'].cpu())
                        # 恢复CUDA RNG状态
                        torch.cuda.set_rng_state_all([_.cpu() for _ in states['cuda_rng_state']])
                        # 恢复NumPy RNG状态
                        np.random.set_state(states['numpy_rng_state'])
                        print(f"=> Random states restored for rank {global_rank}")
                    else:
                        print(f"=> Warning: No random states found for rank {global_rank}")
                else:
                    print(f"=> Warning: No all_states found in checkpoint, this may not resume correctly")
                print("↑" * len(msg))

            # 如果是分布式训练，恢复 DistributedSampler 的状态
            if args.distributed:
                msg = "↓" * 20 + "Restore DistributedSampler" + "↓" * 20
                print(msg)
                if 'sampler_epoch' in checkpoint:
                    if isinstance(self.dataloader.sampler, torch.utils.data.distributed.DistributedSampler):
                        self.dataloader.sampler.set_epoch(checkpoint['sampler_epoch'])
                        print(f"=> DistributedSampler set to epoch {checkpoint['sampler_epoch']}")
                else:
                    print(f"=> Warning: No sampler_epoch found in checkpoint, this may not resume correctly")
                print("↑" * len(msg))

            print(f"=> Loaded checkpoint '{resume_file}' (epoch {checkpoint['epoch']})")
            
        else:
            if args.get("test_only", False):
                raise ValueError(f"=> No checkpoint found at '{resume_file}'")
            print("=> no checkpoint found at '{}'".format(resume_file))
        

def adjust_learning_rate(optimizer, epoch, args):
    """Decays the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs 
    else:
        lr = args.lr * 0.5 * (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr

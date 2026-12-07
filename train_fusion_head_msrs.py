import torch
import models as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
import os
from data.VIDataset import FusionDataset as FD
import torch.backends.cudnn as cudnn
import joblib
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',
                        default='1e-6lr_32batch_size_10epochs_1LP_1Lg',
                        help='model name: (default: arch+timestamp)')
    parser.add_argument('-c', '--config', type=str, default='config/fusion_train.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'test'],
                        help='Run either train(training + validation) or testing', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_eval', action='store_true')

    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)

    opt = Logger.dict_to_nonedict(opt)

    if not os.path.exists('models/%s' %args.name):
        os.makedirs('models/%s' %args.name)
    joblib.dump(args, 'models/%s/args.pkl' % args.name)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('test', opt['path']['log'], 'test', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train' and args.phase != 'val':
            print("Creating train dataloader.")
            train_dataset = FD(split='train',
                               crop_size=dataset_opt['resolution'],
                               ir_path='....../',
                               vi_path='....../',
                               is_crop=False)

            print("the training dataset is length:{}".format(train_dataset.length))
            train_loader = DataLoader(
                dataset=train_dataset,
                batch_size=dataset_opt['batch_size'],
                shuffle=True,
                num_workers=1,
                pin_memory=True,
                drop_last=True,
            )
            train_loader.n_iter = len(train_loader)

    logger.info('Initial Dataset Finished')

    diffusion = Model.create_model(opt)
    logger.info('Initial Diffusion Model Finished')

    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule'][opt['phase']], schedule_phase=opt['phase'])

    fussion_net = Model.create_fusion_model(opt)

    n_epoch = opt['train']['n_epoch']
    best_mF1 = 0.0
    start_epoch = 0
    if opt['phase'] == 'train':
        for current_epoch in range(start_epoch, n_epoch):
            train_result_path = '{}/train/{}'.format(opt['path']
                                                     ['results'], current_epoch)
            train_checkpoint_path = '{}/train/{}'.format(opt['path']
                                                     ['checkpoint'], current_epoch)
            os.makedirs(train_result_path, exist_ok=True)
            os.makedirs(train_checkpoint_path, exist_ok=True)

            message = 'lr: %0.7f\n \n' % fussion_net.optDF.param_groups[0]['lr']
            logger.info(message)
            for current_step, (train_data, _) in enumerate(train_loader):
                diffusion.feed_data(train_data)
                fes = []
                fds = []
                for t in opt['model_df']['t']:
                    fe_t, fd_t = diffusion.get_feats(t=t)
                    if opt['model_df']['feat_type'] == "dec":
                        fds.append(fd_t)
                        del fd_t
                    else:
                        fes.append(fe_t)
                        del fe_t


                fussion_net.feed_data(fds, train_data)
                fussion_net.optimize_parameters()

                if current_step % opt['train']['train_print_freq'] == 0:
                    # message
                    fussion_net.update_loss()
                    logs = fussion_net.get_current_log()
                    message = '[Training FS]. epoch: [%d/%d]. Itter: [%d/%d], ' \
                              'All_loss: %.5f,Pixel_loss: %.5f, g_loss: %.5f' % \
                              (current_epoch, n_epoch - 1, current_step, len(train_loader), logs['l_all'],
                               logs['l_pixel'], logs['l_g'])
                    logger.info(message)

            visuals = fussion_net.get_current_visuals()
            grid_img = torch.cat((visuals['pred_rgb'].detach(),
                                  visuals['gt_vis'],
                                  visuals['gt_ir']), dim=0)
            grid_img = Metrics.tensor2img(grid_img)

            if (current_epoch+1) % 1 == 0:
                fussion_net.save_network(current_epoch)

        fussion_net._update_lr_schedulers()
        logger.info('End of fusion training.')
        fussion_net.save_network(current_epoch)
        # scheduler.step()  # adjust lr
        if (current_epoch + 1) % 1 == 0:
            torch.save(fussion_net.state_dict(), 'models/%s/model_{}.pth'.format(current_epoch + 1) % args.name)
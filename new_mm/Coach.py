import torch
from Log import log_print
from Args import args
import numpy as np
import scipy.sparse as sp
from utility import *
from Model import Model
import math


class Coach:
    def __init__(self, handler):
        self.handler = handler
        self.handler.load_data()
        self.n_user = handler.n_user
        self.n_item = handler.n_item
        log_print(args)
        log_print('USER', self.n_user, 'ITEM', self.n_item)
        log_print('NUM OF INTERACTIONS', self.handler.trn_loader.dataset.__len__())
        self.metrics = dict()
        mets = ['Loss', 'preLoss', 'prediction','Recall', 'NDCG']
        for met in mets:
            self.metrics['Train' + met] = list()
            self.metrics['Test' + met] = list()
        setup_seed(args.random_seed)

    def makePrint(self, name, ep, reses, save):
        ret = 'Epoch %d/%d, %s: ' % (ep, args.epoch, name)
        for metric in reses:
            val = reses[metric]
            ret += '%s = %.4f, ' % (metric, val)
            tem = name + metric
            if save and tem in self.metrics:
                self.metrics[tem].append(val)
        ret = ret[:-2] + '  '
        return ret

    def run(self):
        self.prepareModel()
        log_print('Model Prepared')

        best_epoch = 0
        best_recall_20 = 0
        best_results = ()
        log_print('Model Initialized')

        for ep in range(0, args.epoch):
            start_time = time.time()
            tstFlag = (ep % args.tstEpoch == 0)
            loss = self.trainEpoch()
            if args.report_epoch:
                if ep % 1 == 0:
                    log_print(
                        "Epoch {:03d}; ".format(ep)
                        + "Train loss: {:.4f}; ".format(loss)
                        + "Time cost: "
                        + time.strftime("%H: %M: %S", time.gmtime(time.time() - start_time))
                    )
            if tstFlag:
                eval_start = time.time()
                reses = self.testEpoch()
                if reses['Recall'][1] > best_recall_20:
                    torch.save(self.model.state_dict(), 'item_best_model.pt')
                    best_epoch = ep
                    best_recall_20 = reses['Recall'][1]
                    best_results = reses
                log_print(
                    "Evalution cost: "
                    + time.strftime("%H: %M: %S", time.gmtime(time.time() - eval_start))
                )
                print_results(None, test_result=reses)
                log_print(
                    "----------------------------------------------------------------"
                )
        print_results(test_result=best_results)

    def prepareModel(self):
        self.topN=[10, 20, 50, 100]
        self.device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
        self.model=Model(self.n_user,self.n_item,self.handler.image_feat,self.handler.text_feat,self.handler.graph,self.handler.adj_trn,self.device)


        # 根据选择的优化器类型初始化优化器
        if args.optimizer == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay
            )
        elif args.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay
            )
        elif args.optimizer == "adagrad":
            self.optimizer = torch.optim.Adagrad(
                self.model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay
            )
        elif args.optimizer == "rmsprop":
            self.optimizer = torch.optim.RMSprop(
                self.model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay
            )

    def trainEpoch(self):
        self.model.pre_epoch_processing()
        trnLoader = self.handler.trn_loader
        for _, batch in enumerate(trnLoader):
            user, item = batch
            user = user.long().to(self.device)
            pos = item.long().to(self.device)
            negs=trnLoader.dataset.negSampling(pos,user)
            neg = torch.tensor(negs).long().to(self.device)
            loss=self.model(user,pos,neg)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return loss

    def testEpoch(self):
        tstLoader = self.handler.tst_loader
        epRecall, epNdcg, epPrecision,epMRR = None,None,None,None
        num = math.ceil(tstLoader.dataset.__len__()/args.tstBat)
        for usr, trnMask  in tstLoader:
            usr = usr.long().to(self.device)
            tst_users_tensor=usr.clone().detach().to(self.device)
            trnMask_tensor = trnMask.clone().detach().to(self.device)
            prediction=self.model.prediction(tst_users_tensor,self.handler.dict)
            prediction=prediction* (1 - trnMask_tensor) - trnMask_tensor * 1e8
            _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
            topK = topK.cpu().detach().numpy().tolist()
            predict_items=[]
            predict_items.extend(topK)
            tstLocs_np = np.array(self.handler.tst_loader.dataset.tstLocs, dtype=object)  # 将其转换为 NumPy 数组
            target_items = tstLocs_np[usr.cpu()]  # 使用 NumPy 的高级索引来批量获取
            precision, recall, NDCG, MRR = computeTopNAccuracy(target_items, predict_items, self.topN)
            def accumulate(epMetric, metric):
                if epMetric is None:
                    return metric
                else:
                    return [epMetric[j] + metric[j] for j in range(len(metric))]

            # 使用辅助函数来简化累加
            epRecall = accumulate(epRecall, recall)
            epNdcg = accumulate(epNdcg, NDCG)
            epPrecision = accumulate(epPrecision, precision)
            epMRR = accumulate(epMRR, MRR)
        ret = dict()
        ret['Recall'] = [x / num for x in epRecall]
        ret['NDCG'] = [x / num for x in epNdcg]
        ret['Precision'] = [x / num for x in epPrecision]
        ret['MRR'] = [x / num for x in epMRR]
        return ret
import argparse
from time import time
import sys
import torch
from torch.utils.data import DataLoader
import dataset
from model import *
from utils import *
import logging
from datetime import datetime
import os

def setup_logging(dataset):

    log_dir = "../CRA-SHNN/log"
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []
    formatter = logging.Formatter(
        '%(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    log_filename = f"{dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log_filepath = os.path.join(log_dir, log_filename)
    
    file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info(f"Log file: {log_filename}")
    
    return logger

def parse_args():
    parser = argparse.ArgumentParser(description="Go CRA_SHNN for bundle recommendation")
    parser.add_argument("--lr", type=float, default=5e-3, help="the learning rate")
    parser.add_argument("--dataset",type=str,default="MOOCCube",help="available datasets: [Youshu ,MOOCCube]")
    parser.add_argument("--epochs", type=int, default=120, help="the number of epochs")
    parser.add_argument("--dp", type=float, default=0.2, help="the dropout rate")
    parser.add_argument("--alpha", type=int, default=8, help="alpha in UIBloss")
    parser.add_argument("--l2_norm", type=float, default=0.1, help="l2 norm")
    parser.add_argument("--emb_size", type=int, default=128, help="embedding size")
    parser.add_argument("--threshold", type=int, default=10, help="hypergraph threshold")
    parser.add_argument("--split_num", type=int, default=16, help="graph split number")
    parser.add_argument("--residual", type=float, default=0.7, help="embedding residual connection")
    parser.add_argument("--item_eb", type=float, default=0.03, help="enhancement of items for bundles")
    parser.add_argument("--item_eu", type=float, default=0.01, help="enhancement of items for users")
    parser.add_argument("--enhance_weight", type=float, default=0.9, help="weight of items enhancement")
    args = parser.parse_args()
    

    if 'logging' in globals():
        logging.info("=" * 60)
        logging.info("ARGUMENTS PARSED FROM COMMAND LINE")
        logging.info("=" * 60)

        table_data = []
        for key, value in vars(args).items():
            table_data.append([f"--{key}", str(value)])

        for row in table_data:
            logging.info(f"{row[0]:<15} : {row[1]}")
        logging.info("=" * 60)
    
    return args


def train(model, epoch, loader, optim, device, loss_func):
    
    prefetcher = data_prefetcher(loader, device)
    model.train()
    start = time()
    i = 0
    users, bundles = prefetcher.next()
    while users is not None:
        i += 1
        optim.zero_grad()
        modelout = model(users, bundles)
        loss = loss_func(modelout, batch_size=loader.batch_size)
        loss.backward()
        optim.step()
        if i % 20 == 0:
            logging.info(
                "U-B Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                    epoch,
                    (i + 1) * loader.batch_size,
                    len(loader.dataset),
                    100.0 * (i + 1) / len(loader),
                    loss,
                )
            )
        users, bundles = prefetcher.next()
    logging.info("Train Epoch: {}: time = {:d}s".format(epoch, int(time() - start)))
    return loss


def test(model, loader, device, metrics):
    model.eval()
    for metric in metrics:
        metric.start()
    start = time()
    with torch.no_grad():
        rs = model.propagate()
        for users, ground_truth_u_b, train_mask_u_b in loader:
            pred_b = model.evaluate(rs, users.to(device))
            pred_b -= 1e8 * train_mask_u_b.to(device)
            for metric in metrics:
                metric(pred_b, ground_truth_u_b.to(device))
    logging.info("Test: time={:.5f}s".format(int(time() - start)))
    
    result_str = ""
    for metric in metrics:
        metric.stop()
        result_str += "{}:{}\t".format(metric.get_title(), metric.metric)
    logging.info(result_str)
    return metrics


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


def main():
    args = parse_args()
    setup_logging(args.dataset)
    device = torch.device("cuda:2")
    logging.info(f"device:{device}")
    set_seed(123)
    (
        bundle_train_data,
        bundle_test_data,
        item_data,
        assist_data,
    ) = dataset.get_dataset(args.dataset, path="../CRA-SHNN/data")
    if args.dataset == "Youshu":
        batch_size = 1024

    else:
        batch_size = 2048
    train_loader = DataLoader(
        bundle_train_data, batch_size, True, num_workers=8, pin_memory=True

    )
    test_loader = DataLoader(
        bundle_test_data, 4096, False, num_workers=16, pin_memory=True

    )

    ub_graph = bundle_train_data.ground_truth_u_b
    ui_graph = item_data.ground_truth_u_i
    bi_graph = assist_data.ground_truth_b_i

    metrics = [
        Recall(5),
        NDCG(5),
        Recall(10),
        NDCG(10),
        Recall(20),
        NDCG(20),
    ]
    loss_func = UIBLoss(alpha=args.alpha)
    graph = [ui_graph, bi_graph, ub_graph]
    model = CRA_SHNN(graph, device, args.dp, args.l2_norm,args.dataset,args).to(device)
    logging.info("num parameters")
    logging.info(f"{sum(p.numel() for p in model.parameters())}")
    # op
    op = torch.optim.AdamW(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        op, milestones=[35, 55, 75], gamma=0.5
    )
    logging.info("=" * 60)
    logging.info(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Arguments: {args}")
    logging.info("=" * 60)
    
    for epoch in range(args.epochs):
        logging.info(f"\n{'='*50}")
        logging.info(f"Epoch {epoch+1}/{args.epochs}")
        logging.info(f"{'='*50}")
        
        train(model, epoch + 1, train_loader, op, device, loss_func)
        test(model, test_loader, device, metrics)
        scheduler.step()

    logging.info("=" * 60)
    logging.info(f"Training finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()


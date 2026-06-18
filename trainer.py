import os
import numpy as np
from sklearn import metrics
import torch
import torch.nn as nn
import torch.nn.functional as F

from cont_loss import cont_loss
from core import save_json


def Trainer(
    model,
    optimizer,
    train_dl,
    val_dl,
    test_dl,
    config,
    training_mode,
    device,
    experiment_log_dir,
    logger=None,
    result_json_path=None,
    prediction_npz_path=None,
    run_context=None,
):
    """璁粌涓绘祦绋嬨€?

    璇ュ嚱鏁拌礋璐ｅ畬鏁寸殑涓€娆″疄楠屽懆鏈燂細
    1) 鎸?epoch 鎵ц璁粌涓庨獙璇佸苟璁板綍 history锛?
    2) 淇濆瓨鏈€缁堟潈閲嶏紱
    3) 鍦ㄩ潪鑷洃鐫ｆā寮忎笅鎵ц娴嬭瘯骞朵繚瀛樼粯鍥炬墍闇€浜х墿锛?
    4) 钀界洏 metrics.json 涓?predictions.npz銆?

    璇存槑锛?
    - `result_json_path` 鎻愪緵璁粌鏇茬嚎鏁版嵁锛?
    - `prediction_npz_path` 鎻愪緵娣锋穯鐭╅樀/ROC/t-SNE 鎵€闇€鐨勯娴嬫鐜囦笌鐗瑰緛銆?
    """
    log = logger.info if logger is not None else print
    log('========== Model Training ==========')
    class_weights = getattr(config, "class_weights", None)
    if class_weights is not None and training_mode != "sl":
        class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        log(f"Using class weights: {class_weights.detach().cpu().tolist()}")
    else:
        criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, config.num_epoch + 1):
        train_loss, train_acc, train_precision, train_recall, train_f1 = model_train(model, optimizer, criterion, train_dl, config, training_mode, device)
        val_loss, val_acc, _, _, val_precision, val_recall, val_f1, _, _, _ = model_evaluate(model, val_dl, training_mode, device)
        log(f'\nEpoch : {epoch}\n'
            f'Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc:2.4f} | Train precision: {train_precision:.4f} | Train recall: {train_recall:.4f} | Train F1: {train_f1:.4f}\n'
            f'Valid Loss: {val_loss:.4f} | Valid Accuracy: {val_acc:2.4f} | Valid precision: {val_precision:.4f} | Valid recall: {val_recall:.4f} | Valid F1: {val_f1:.4f}')
        history.append(
            {
                # history 涓瘡涓瓧娈甸兘鐢ㄤ簬鍚庣画鏇茬嚎缁樺浘銆?
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "train_precision": float(train_precision),
                "train_recall": float(train_recall),
                "train_f1": float(train_f1),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "val_precision": float(val_precision),
                "val_recall": float(val_recall),
                "val_f1": float(val_f1),
            }
        )

    # 淇濆瓨妯″瀷
    os.makedirs(os.path.join(experiment_log_dir, "saved_models"), exist_ok=True)
    chkpoint = {'model_state_dict': model.state_dict()}
    torch.save(chkpoint, os.path.join(experiment_log_dir, "saved_models", f'ckp_last.pt'))
    log(f"妯″瀷宸蹭繚瀛? {os.path.join(experiment_log_dir, 'saved_models', 'ckp_last.pt')}")

    # 鑷洃鐫ｄ笅涓嶉渶瑕佽繘琛屾祴璇?
    test_metrics = None
    outs, trgs, probs, feats, inputs = [], [], [], [], []
    if training_mode != 'sl':
        log('========== Model Testing ==========')
        # return_extra=True 时会额外返回概率和特征，供 ROC / t-SNE 使用
        test_loss, test_acc, outs, trgs, test_precision, test_recall, test_f1, probs, feats, inputs = model_evaluate(
            model,
            test_dl,
            training_mode,
            device,
            return_extra=True,
        )
        log(f'Test loss:{test_loss:0.4f} | Test Accuracy: {test_acc:0.4f} | Test precision: {test_precision:.4f} | Test recall: {test_recall:.4f} | Test F1: {test_f1:.4f}')

        class_precision, class_recall, class_f1, class_support = metrics.precision_recall_fscore_support(
            trgs,
            outs,
            labels=np.unique(trgs),
            zero_division=0,
        )
        class_metrics = {}
        for i, label in enumerate(np.unique(trgs)):
            class_metrics[str(int(label))] = {
                "precision": float(class_precision[i]),
                "recall": float(class_recall[i]),
                "f1": float(class_f1[i]),
                "support": int(class_support[i]),
            }

        test_metrics = {
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "test_precision": float(test_precision),
            "test_recall": float(test_recall),
            "test_f1": float(test_f1),
            "class_metrics": class_metrics,
        }

    result_payload = {
        "run_context": run_context or {},
        "training_mode": training_mode,
        "history": history,
        "test_metrics": test_metrics,
    }

    test_window_metadata = getattr(config, "test_window_metadata", {})

    if result_json_path is not None:
        save_json(result_json_path, result_payload)
        log(f"瀹為獙鎸囨爣宸蹭繚瀛? {result_json_path}")

    if prediction_npz_path is not None and len(outs) > 0:
        processed_count = len(outs)
        aligned_test_window_metadata = {
            key: np.array(value[:processed_count]) for key, value in test_window_metadata.items()
        }
        probs_arr = probs if isinstance(probs, np.ndarray) else (np.concatenate(probs, axis=0) if len(probs) > 0 else np.array([]))
        feats_arr = feats if isinstance(feats, np.ndarray) else (np.concatenate(feats, axis=0) if len(feats) > 0 else np.array([]))
        inputs_arr = inputs if isinstance(inputs, np.ndarray) else (np.concatenate(inputs, axis=0) if len(inputs) > 0 else np.array([]))
        if probs_arr.ndim == 2 and probs_arr.shape[1] > 1:
            prob_normal = probs_arr[:, 0]
            prob_leak = probs_arr[:, 1]
        elif probs_arr.ndim == 1 and probs_arr.size == processed_count * 2:
            probs_arr = probs_arr.reshape(processed_count, 2)
            prob_normal = probs_arr[:, 0]
            prob_leak = probs_arr[:, 1]
        else:
            prob_leak = probs_arr.reshape(-1)
            prob_normal = 1.0 - prob_leak
        np.savez(
            prediction_npz_path,
            outs=np.array(outs),
            trgs=np.array(trgs),
            y_pred=np.array(outs),
            y_true=np.array(trgs),
            probs=probs_arr,
            prob_leak=prob_leak,
            prob_normal=prob_normal,
            features=feats_arr,
            inputs=inputs_arr,
            window_source_file=np.array(aligned_test_window_metadata.get("source_file", [])),
            window_start_idx=np.array(aligned_test_window_metadata.get("start_idx", [])),
            window_end_idx=np.array(aligned_test_window_metadata.get("end_idx", [])),
            window_start_time=np.array(aligned_test_window_metadata.get("start_time", [])),
            window_end_time=np.array(aligned_test_window_metadata.get("end_time", [])),
        )
        log(f"棰勬祴缁撴灉宸蹭繚瀛? {prediction_npz_path}")

    log('========== Done! ==========')
    return result_payload


def model_train(model, optimizer, criterion, train_dl, config, training_mode, device):
    """鍗曚釜 epoch 鐨勮缁冮€昏緫銆?

    杩斿洖鍊间负 epoch 绾у潎鍊兼寚鏍囷細
    (loss, acc, precision, recall, f1)銆?
    鍦?`sl` 妯″紡涓嬶紝浠呬紭鍖栧姣旀崯澶憋紝鍒嗙被鎸囨爣缃?0銆?
    """
    total_loss = []
    total_acc = []
    total_precision = []
    total_recall = []
    total_f1 = []
    model.train()

    for i, (data, label, aug1, aug2) in enumerate(train_dl):
        data, label = data.float().to(device), label.long().to(device)  # 鍘熸暟鎹笌鏍囩
        aug1, aug2 = aug1.float().to(device), aug2.float().to(device)  # 涓ょ澧炲己鏁版嵁
        B, C, L = data.shape  # 淇濈暀缁村害淇℃伅锛屼究浜庡悗缁墿灞曢伄鎸￠噸寤哄垎鏀€?

        optimizer.zero_grad()

        # 鎹熷け璁＄畻
        if training_mode == 'sl':
            pred1, feature1 = model(aug1)
            pred2, feature2 = model(aug2)
            loss1 = cont_loss(feature1, feature2, temperature=0.1, pooling_type="mean")
            loss2 = cont_loss(feature1, feature2, temperature=0.1, pooling_type="max")

            # mask1 = generate_block_mask(B, C, L, num_blocks=5, device=device)
            # masked_aug1 = aug1 * (1 - mask1)
            # _, _, rebuild1 = model(masked_aug1)
            # loss3 = rebuild_loss(rebuild1, aug2, mask1)
            # mask2 = generate_block_mask(B, C, L, num_blocks=5, device=device)
            # masked_aug2 = aug2 * (1 - mask2)
            # _, _, rebuild2 = model(masked_aug2)
            # loss4 = rebuild_loss(rebuild2, aug1, mask2)

            # 褰撳墠鐗堟湰鑷洃鐫ｆ崯澶变粎鐢变袱绉嶆睜鍖栨柟寮忕殑瀵规瘮鎹熷け缁勬垚銆?
            loss = loss1 + loss2
        else:
            # 鍙湁ours妯″瀷鏈夌涓変釜閲嶅缓缁撴灉
            pred, _ = model(data)
            loss = criterion(pred, label)

            predd = pred.detach().argmax(dim=1).cpu()
            labell = label.data.cpu()

            # metrics璁＄畻鎸囨爣锛屼簩鍒嗙被鐢╞inary锛屽鍒嗙被鐢╩acro銆乵icro
            accuracy = metrics.accuracy_score(labell, predd)
            precision = metrics.precision_score(labell, predd, average='macro', zero_division=0)
            recall = metrics.recall_score(labell, predd, average='macro', zero_division=0)
            f1 =  metrics.f1_score(labell, predd, average='macro', zero_division=0)
            total_acc.append(accuracy)
            total_precision.append(precision)
            total_recall.append(recall)
            total_f1.append(f1)

        # 鏍囧噯鍙嶅悜浼犳挱涓夋锛氱疮璁oss -> backward -> step銆?
        total_loss.append(loss.item())
        loss.backward()
        optimizer.step()

    total_loss = torch.tensor(total_loss).mean()

    # 鎸囨爣璁＄畻
    if training_mode == "sl":
        total_acc = 0
        total_precision = 0
        total_recall = 0
        total_f1 = 0
    else:
        total_acc = torch.tensor(total_acc).mean()
        total_precision = torch.tensor(total_precision).mean()
        total_recall = torch.tensor(total_recall).mean()
        total_f1 = torch.tensor(total_f1).mean()

    return total_loss, total_acc, total_precision, total_recall, total_f1
        

def model_evaluate(model, val_dl, training_mode, device, return_extra=False):
    """楠岃瘉/娴嬭瘯璇勪及閫昏緫銆?

    鍙傛暟锛?
    - return_extra=False: 浠呰繑鍥炲熀纭€鎸囨爣鍜岄娴嬫爣绛撅紱
    - return_extra=True: 棰濆杩斿洖 `probs` 涓?`features`锛岀敤浜?ROC 涓?t-SNE銆?

    杩斿洖椤哄簭鍥哄畾涓猴細
    loss, acc, outs, trgs, precision, recall, f1, probs_arr, feats_arr
    """
    total_loss = []
    total_acc = []
    total_precision = []
    total_recall = []
    total_f1 = []
    model.eval()

    criterion = nn.CrossEntropyLoss()
    outs = []
    trgs = []
    probs = []
    feats = []
    inputs = []

    with torch.no_grad():
        for data, label, _, _ in val_dl:
            data, label = data.float().to(device), label.long().to(device)

            if training_mode == 'sl':
                pass
            else: 
                # 鍙湁ours妯″瀷鏈夌涓変釜閲嶅缓缁撴灉
                pred, feature = model(data)
                loss = criterion(pred, label)
                total_loss.append(loss.item())

                predd = pred.detach().argmax(dim=1).cpu()
                labell = label.data.cpu()

                # metrics璁＄畻鎸囨爣锛屼簩鍒嗙被鐢╞inary锛屽鍒嗙被鐢╩acro銆乵icro
                accuracy = metrics.accuracy_score(labell, predd)
                precision = metrics.precision_score(labell, predd, average='macro', zero_division=0)
                recall = metrics.recall_score(labell, predd, average='macro', zero_division=0)
                f1 =  metrics.f1_score(labell, predd, average='macro', zero_division=0)
                total_acc.append(accuracy)
                total_precision.append(precision)
                total_recall.append(recall)
                total_f1.append(f1)

                pred_label = pred.detach().argmax(dim=1).cpu().numpy()
                outs.extend(pred_label.tolist())
                trgs.extend(label.data.cpu().numpy().tolist())

                if return_extra:
                    # 概率用于 ROC，特征用于 t-SNE
                    pred_prob = F.softmax(pred, dim=1).detach().cpu().numpy()
                    pooled_feature = feature.detach().mean(dim=2).cpu().numpy()
                    probs.append(pred_prob)
                    feats.append(pooled_feature)
                    inputs.append(data.detach().cpu().numpy())
    
    if training_mode != "sl":
        total_loss = torch.tensor(total_loss).mean()  # average loss 骞冲潎鎹熷け
    else:
        total_loss = 0

    if training_mode == "sl":
        total_acc = 0
        total_precision = 0
        total_recall = 0
        total_f1 = 0
        return total_loss, total_acc, [], [], total_precision, total_recall, total_f1, np.array([]), np.array([]), np.array([])
    else:
        total_acc = torch.tensor(total_acc).mean()  # average acc 骞冲潎鍑嗙‘搴?
        total_precision = torch.tensor(total_precision).mean()
        total_recall = torch.tensor(total_recall).mean()
        total_f1 = torch.tensor(total_f1).mean()

    outs = np.array(outs, dtype=np.int64)
    trgs = np.array(trgs, dtype=np.int64)
    # 按 batch 拼接，保持与 y_true 一一对应
    probs_arr = np.concatenate(probs, axis=0) if probs else np.array([])
    feats_arr = np.concatenate(feats, axis=0) if feats else np.array([])
    inputs_arr = np.concatenate(inputs, axis=0) if inputs else np.array([])

    return total_loss, total_acc, outs, trgs, total_precision, total_recall, total_f1, probs_arr, feats_arr, inputs_arr


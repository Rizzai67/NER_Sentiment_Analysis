import torch
import torch.nn as nn
from tqdm import tqdm
from config import DEVICE

def train_epoch(model,dataloader,optimizer,scheduler,criterion):

    model.train()
    total_loss=0
    correct=0
    total_sample=0

    for batch in tqdm(dataloader,desc="Training"):
        #Move to device
        input_ids=batch['input_ids'].to(DEVICE)
        attention_mask=batch['attention_mask'].to(DEVICE)
        labels=batch['label'].to(DEVICE)

        optimizer.zero_grad()
        
        logits=model(input_ids,attention_mask)

        loss=criterion(logits,labels)

        loss.backward()

        #clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)

        #update weights
        optimizer.step()
        scheduler.step()

        #calc accuracy
        preds=torch.argmax(logits,dim=1)
        correct+=(preds==labels).sum().item()

        total_loss+=loss.item()
        total_samples+=input_ids.size(0)

    avg_loss=total_loss/len(dataloader)
    accuracy=correct/total_samples

def evaluate(model,dataloader,criterion):

    model.eval()
    total_loss=0
    correct=0
    total_samples=0

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            
            # Calculate loss
            loss = criterion(logits, labels)
            
            # Calculate accuracy
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            
            total_loss += loss.item()
            total_samples += input_ids.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total_samples
    
    return avg_loss, accuracy

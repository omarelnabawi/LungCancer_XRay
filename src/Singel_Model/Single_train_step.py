from csv import writer
from datetime import datetime
import os
from pathlib import Path
from sched import scheduler

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from typing import Dict, List, Tuple, Optional
def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               device: torch.device) -> Tuple[float, float]:
  """Trains a PyTorch model for a single epoch.

  Turns a target PyTorch model to training mode and then
  runs through all of the required training steps (forward
  pass, loss calculation, optimizer step).

  Args:
    model: A PyTorch model to be trained.
    dataloader: A DataLoader instance for the model to be trained on.
    loss_fn: A PyTorch loss function to minimize.
    optimizer: A PyTorch optimizer to help minimize the loss function.
    device: A target device to compute on (e.g. "cuda" or "cpu").

  Returns:
    A tuple of training loss and training accuracy metrics.
    In the form (train_loss, train_accuracy). For example:

    (0.1112, 0.8743)
  """
  # Put model in train mode
  model.train()

  # Setup train loss and train accuracy values
  train_loss, train_acc = 0, 0

  # Loop through data loader data batches
  # Loop through data loader data batches
  for batch, batch_data in enumerate(dataloader):
      
      # 1. فك الـ Tuple المكون من (الصورة، الـ Label)
      # لو الـ DataLoader باعت الداتا مغلفة كـ tuple، هنفكها يدوياً
      if isinstance(batch_data, (tuple, list)):
          X, y = batch_data[0], batch_data[1]
      else:
          X, y = batch_data
          
      # 2. التأكد التام أن الـ y (الـ Labels) تم تحويلها إلى Tensor أرقام وليس نصوص أو أرقام عادية
      if not isinstance(y, torch.Tensor):
          y = torch.tensor(y, dtype=torch.long)
      elif y.dtype == torch.float32 or y.dtype == torch.float64:
          y = y.to(torch.long) # دالة الخسارة CrossEntropy متوقعة Long Tensor
      # Send data to target device
      X, y = X.to(device), y.to(device)

      # 1. Forward pass
      y_pred = model(X)

      # 2. Calculate  and accumulate loss
      loss = loss_fn(y_pred, y)
      train_loss += loss.item() 

      # 3. Optimizer zero grad
      optimizer.zero_grad()

      # 4. Loss backward
      loss.backward()

      # 5. Optimizer step
      optimizer.step()

      # Calculate and accumulate accuracy metric across all batches
      y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
      train_acc += (y_pred_class == y).sum().item()/len(y_pred)



  # Adjust metrics to get average loss and accuracy per batch 
  train_loss = train_loss / len(dataloader)
  train_acc = train_acc / len(dataloader)
  return train_loss, train_acc

def test_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device) -> Tuple[float, float]:
  
  # Put model in eval mode
  model.eval() 

  # Setup test loss and test accuracy values
  test_loss, test_acc = 0, 0

  # Turn on inference context manager
  with torch.inference_mode():
      # Loop through DataLoader batches
      for batch, batch_data in enumerate(dataloader):
          
          # 1. فك الـ Tuple المكون من (الصورة، الـ Label)
          # لو الـ DataLoader باعت الداتا مغلفة كـ tuple، هنفكها يدوياً
          if isinstance(batch_data, (tuple, list)):
              X, y = batch_data[0], batch_data[1]
          else:
              X, y = batch_data
              
          # 2. التأكد التام أن الـ y (الـ Labels) تم تحويلها إلى Tensor أرقام وليس نصوص أو أرقام عادية
          if not isinstance(y, torch.Tensor):
              y = torch.tensor(y, dtype=torch.long)
          elif y.dtype == torch.float32 or y.dtype == torch.float64:
              y = y.to(torch.long) # دالة الخسارة CrossEntropy متوقعة Long Tensor
          
          # Send data to target device
          X, y = X.to(device), y.to(device)

          # 1. Forward pass
          test_pred_logits = model(X)

          # 2. Calculate and accumulate loss
          loss = loss_fn(test_pred_logits, y)
          test_loss += loss.item()

          # Calculate and accumulate accuracy
          test_pred_labels = test_pred_logits.argmax(dim=1)
          test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

  # Adjust metrics to get average loss and accuracy per batch 
  test_loss = test_loss / len(dataloader)
  test_acc = test_acc / len(dataloader)
  return test_loss, test_acc

def train(model: torch.nn.Module, 
          model_name: str,
          train_dataloader: torch.utils.data.DataLoader, 
          test_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device,
          Model_save_Folder: Optional[str] = None,
          val_dataloader: Optional[torch.utils.data.DataLoader] = None,
          scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None) -> Dict[str, List]:
  
  current_date = datetime.now().strftime("%Y-%m-%d-%H-%M")
  current_file_path = Path(__file__).resolve()
  project_root = current_file_path.parent.parent
    
  folder_name = Model_save_Folder 
  initial_path = f"{project_root}/Model/Single_models/{folder_name}/Model_tracking_{model_name}_{current_date}"
  os.makedirs(os.path.dirname(initial_path), exist_ok=True)
    
  writer=SummaryWriter(initial_path)
  """Trains and validates a PyTorch model.

  Passes a target PyTorch models through train_step() and test_step()
  functions for a number of epochs, training and validating the model
  in the same epoch loop. If `val_dataloader` is provided it will be
  used for validation during training. Otherwise `test_dataloader` is
  used (backwards-compatible behavior).

  Calculates, prints and stores evaluation metrics throughout.

  Args:
    model: A PyTorch model to be trained and tested.
    model_name: Name used for saving checkpoints and TensorBoard runs.
    train_dataloader: A DataLoader instance for the model to be trained on.
    test_dataloader: A DataLoader instance (used as fallback for validation).
    optimizer: A PyTorch optimizer to help minimize the loss function.
    loss_fn: A PyTorch loss function to calculate loss on datasets.
    epochs: An integer indicating how many epochs to train for.
    device: A target device to compute on (e.g. "cuda" or "cpu").
    val_dataloader: Optional DataLoader used for validation during training.

  Returns:
    A dictionary of training and validation loss as well as training and
    validation accuracy metrics. Each metric has a value in a list for
    each epoch.
  """
  # Create empty results dictionary
  results = {"train_loss": [],
      "train_acc": [],
      "val_loss": [],
      "val_acc": []
  }
  best_test_acc=float(.74)
  best_test_loss=float(.7)
  # Loop through training and validation steps for a number of epochs
  for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                            dataloader=train_dataloader,
                                            loss_fn=loss_fn,
                                            optimizer=optimizer,
                                            device=device)
        # Use the provided validation loader if available, otherwise fall back
        # to the originally passed `test_dataloader` (backwards compatible).
        val_loader_for_epoch = val_dataloader if val_dataloader is not None else test_dataloader
        val_loss, val_acc = test_step(model=model,
            dataloader=val_loader_for_epoch,
            loss_fn=loss_fn,
            device=device)
        if scheduler is not None:
                scheduler.step(val_loss)
      # Print out what's happening
        print(
            f"Epoch: {epoch+1} | "
            f"train_loss: {train_loss:.4f} | "
            f"train_acc: {train_acc:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"val_acc: {val_acc:.4f}"
        )

        # Update results dictionary
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)

        ### New: Experiment tracking ###
        # Add loss results to SummaryWriter
        writer.add_scalars(main_tag="Loss", 
                            tag_scalar_dict={"train_loss": train_loss,
                                                "val_loss": val_loss},
                            global_step=epoch)

        # Add accuracy results to SummaryWriter
        writer.add_scalars(main_tag="Accuracy", 
                            tag_scalar_dict={"train_acc": train_acc,
                                                "val_acc": val_acc}, 
                            global_step=epoch)

        # Track the PyTorch model architecture
        writer.add_graph(model=model, 
                            # Pass in an example input
                            input_to_model=torch.randn(32, 3, 224, 224).to(device))
        # 3. 🔥 الفحص السحري: هل الموديل حقق أقل Loss حتى الآن？
        if val_loss < best_test_loss or val_acc > best_test_acc:
            best_test_loss = val_loss  # تحديث الرقم القياسي لأقل Loss
            best_test_acc = val_acc    # تحديث الرقم القياسي لأعلى Accuracy
            best_train_loss = train_loss
            best_train_acc = train_acc
            current_file_path = Path(__file__).resolve()
            project_root = current_file_path.parent.parent
            if Model_save_Folder:
                        best_model_path = f"{project_root}/Model/Single_models/{folder_name}/{model_name}_epoch_{epoch+1}_valL{val_loss:.2f}_valA{val_acc:.2f}.pth"
                # حفظ الأوزان الحالية (state_dict) على الهارد ديسك
            torch.save(obj=model.state_dict(), f=best_model_path)
            print(f"🔥 [إنجاز جديد!] تم حفظ أفضل أوزان للموديل عند الـ Epoch الحالي في: {best_model_path} بـ Loss: {val_loss:.4f}")
    
    # Close the writer
  writer.close()
    
    ### End new ###
  # Return the filled results at the end of the epochs
  return results

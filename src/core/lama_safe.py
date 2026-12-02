"""Restricted loader for official Big-LaMa checkpoint."""
import typing
import torch
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from omegaconf import DictConfig, ListConfig
from omegaconf.base import Metadata, ContainerMetadata
from omegaconf.nodes import AnyNode

def blank_mapping(*args, **kwargs):
    return {}

def load_checkpoint_restricted(path):
    safe=[int,list,dict,ModelCheckpoint,DictConfig,ListConfig,Metadata,ContainerMetadata,AnyNode,typing.Any,(blank_mapping,'collections.defaultdict')]
    with torch.serialization.safe_globals(safe):
        return torch.load(path,map_location='cpu',weights_only=True)

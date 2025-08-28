from typing import AsyncIterator, Iterator, Optional, Union
import torch
from .streamer import AudioStreamer, AsyncAudioStreamer
from .modeling_vibevoice_inference import VibeVoiceInference

class VibeVoiceStreamingAPI:
    """
    A high-level API for streaming audio generation with VibeVoice.
    Supports both synchronous and asynchronous streaming.
    """
    
    def __init__(
        self,
        model: VibeVoiceInference,
        batch_size: int = 1,
        timeout: Optional[float] = None
    ):
        """
        Initialize the streaming API.
        
        Args:
            model: The VibeVoice model instance to use for generation
            batch_size: Number of parallel streams to support (default: 1)
            timeout: Optional timeout for streaming operations (default: None)
        """
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout
        
    def stream(
        self,
        text: Union[str, list[str]],
        speaker_id: Optional[Union[int, list[int]]] = None,
        **generation_kwargs
    ) -> Iterator[torch.Tensor]:
        """
        Stream audio generation synchronously.
        
        Args:
            text: Text to generate audio from. Can be a single string or list of strings
            speaker_id: Optional speaker ID(s) to use. Can be single ID or list
            **generation_kwargs: Additional generation parameters to pass to the model
            
        Returns:
            Iterator yielding audio chunks as they are generated
        """
        # Setup streamer
        streamer = AudioStreamer(
            batch_size=self.batch_size,
            timeout=self.timeout
        )
        
        # Prepare inputs
        if isinstance(text, str):
            text = [text]
        if speaker_id is not None and not isinstance(speaker_id, list):
            speaker_id = [speaker_id]
            
        # Generate with streaming
        self.model.generate(
            text,
            streamer=streamer,
            speaker_ids=speaker_id,
            **generation_kwargs
        )
        
        # Return iterator for first stream (for single stream case)
        return streamer.get_stream(0)
    
    async def astream(
        self,
        text: Union[str, list[str]],
        speaker_id: Optional[Union[int, list[int]]] = None,
        **generation_kwargs
    ) -> AsyncIterator[torch.Tensor]:
        """
        Stream audio generation asynchronously.
        
        Args:
            text: Text to generate audio from. Can be a single string or list of strings
            speaker_id: Optional speaker ID(s) to use. Can be single ID or list
            **generation_kwargs: Additional generation parameters to pass to the model
            
        Returns:
            AsyncIterator yielding audio chunks as they are generated
        """
        # Setup async streamer
        streamer = AsyncAudioStreamer(
            batch_size=self.batch_size,
            timeout=self.timeout
        )
        
        # Prepare inputs
        if isinstance(text, str):
            text = [text]
        if speaker_id is not None and not isinstance(speaker_id, list):
            speaker_id = [speaker_id]
            
        # Generate with streaming
        self.model.generate(
            text,
            streamer=streamer,
            speaker_ids=speaker_id,
            **generation_kwargs
        )
        
        # Return async iterator for first stream (for single stream case)
        return streamer.get_stream(0)
    
    def stream_batch(
        self,
        texts: list[str],
        speaker_ids: Optional[list[int]] = None,
        **generation_kwargs
    ) -> Iterator[dict[int, torch.Tensor]]:
        """
        Stream multiple audio generations in parallel.
        
        Args:
            texts: List of texts to generate audio from
            speaker_ids: Optional list of speaker IDs to use
            **generation_kwargs: Additional generation parameters
            
        Returns:
            Iterator yielding dictionaries mapping stream index to audio chunks
        """
        if len(texts) > self.batch_size:
            raise ValueError(f"Number of texts ({len(texts)}) exceeds batch size ({self.batch_size})")
            
        streamer = AudioStreamer(
            batch_size=self.batch_size,
            timeout=self.timeout
        )
        
        self.model.generate(
            texts,
            streamer=streamer,
            speaker_ids=speaker_ids,
            **generation_kwargs
        )
        
        return iter(streamer)
    
    async def astream_batch(
        self,
        texts: list[str],
        speaker_ids: Optional[list[int]] = None,
        **generation_kwargs
    ) -> AsyncIterator[dict[int, torch.Tensor]]:
        """
        Stream multiple audio generations in parallel asynchronously.
        
        Args:
            texts: List of texts to generate audio from
            speaker_ids: Optional list of speaker IDs to use
            **generation_kwargs: Additional generation parameters
            
        Returns:
            AsyncIterator yielding dictionaries mapping stream index to audio chunks
        """
        if len(texts) > self.batch_size:
            raise ValueError(f"Number of texts ({len(texts)}) exceeds batch size ({self.batch_size})")
            
        streamer = AsyncAudioStreamer(
            batch_size=self.batch_size,
            timeout=self.timeout
        )
        
        self.model.generate(
            texts,
            streamer=streamer,
            speaker_ids=speaker_ids,
            **generation_kwargs
        )
        
        return aiter(streamer)

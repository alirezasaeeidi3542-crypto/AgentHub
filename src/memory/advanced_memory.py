"""
============================================
📦 بسته 2: Advanced Memory System
Dr.Saeeidi Agent - سیستم حافظه پیشرفته
مالکیت فکری: دکتر علیرضا محمدباقری سعیدی
Brand: drsaeeidi agent
============================================
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import json
import hashlib
import asyncio
from collections import defaultdict
import numpy as np
from loguru import logger


# ============================================
# 1. Memory Models
# ============================================

@dataclass
class MemoryItem:
    """یک آیتم حافظه"""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 1.0
    access_count: int = 0
    last_accessed: datetime = field(default_factory=datetime.now)
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "embedding": self.embedding,
            "timestamp": self.timestamp.isoformat(),
            "importance": self.importance,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed.isoformat(),
            "tags": self.tags
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "MemoryItem":
        return cls(
            id=data["id"],
            content=data["content"],
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            importance=data.get("importance", 1.0),
            access_count=data.get("access_count", 0),
            last_accessed=datetime.fromisoformat(data.get("last_accessed", datetime.now().isoformat())),
            tags=data.get("tags", [])
        )


@dataclass
class MemoryQuery:
    """کوئری برای جستجو در حافظه"""
    query_text: str
    top_k: int = 5
    filters: Dict[str, Any] = field(default_factory=dict)
    min_importance: float = 0.0
    time_range: Optional[Tuple[datetime, datetime]] = None


# ============================================
# 2. Base Memory Interface
# ============================================

class BaseMemory(ABC):
    """
    Interface پایه برای تمام سیستم‌های حافظه
    """
    
    @abstractmethod
    async def add(self, content: str, metadata: Dict = None, **kwargs) -> str:
        """اضافه کردن به حافظه"""
        pass
    
    @abstractmethod
    async def get(self, memory_id: str) -> Optional[MemoryItem]:
        """دریافت یک آیتم حافظه"""
        pass
    
    @abstractmethod
    async def search(self, query: MemoryQuery) -> List[MemoryItem]:
        """جستجو در حافظه"""
        pass
    
    @abstractmethod
    async def update(self, memory_id: str, **kwargs) -> bool:
        """آپدیت یک آیتم"""
        pass
    
    @abstractmethod
    async def delete(self, memory_id: str) -> bool:
        """حذف از حافظه"""
        pass
    
    @abstractmethod
    async def clear(self):
        """پاک کردن کل حافظه"""
        pass


# ============================================
# 3. Short-Term Memory (Working Memory)
# ============================================

class ShortTermMemory(BaseMemory):
    """
    حافظه کوتاه‌مدت - برای نگهداری اطلاعات فعلی
    
    - سریع و in-memory
    - ظرفیت محدود
    - داده‌ها expire می‌شوند
    """
    
    def __init__(
        self,
        max_items: int = 100,
        ttl_seconds: int = 3600,  # 1 hour
        verbose: bool = True
    ):
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self.verbose = verbose
        
        self.memory: Dict[str, MemoryItem] = {}
        self.access_order: List[str] = []  # LRU tracking
        
        logger.info(f"Short-Term Memory initialized | Max items: {max_items} | TTL: {ttl_seconds}s")
    
    async def add(
        self,
        content: str,
        metadata: Dict = None,
        importance: float = 1.0,
        tags: List[str] = None
    ) -> str:
        """اضافه کردن به حافظه کوتاه‌مدت"""
        
        # ساخت ID
        memory_id = self._generate_id(content)
        
        # پاک کردن آیتم‌های expire شده
        await self._cleanup_expired()
        
        # اگر حافظه پر شد، قدیمی‌ترین را حذف کن
        if len(self.memory) >= self.max_items:
            await self._evict_oldest()
        
        # ساخت memory item
        item = MemoryItem(
            id=memory_id,
            content=content,
            metadata=metadata or {},
            importance=importance,
            tags=tags or []
        )
        
        self.memory[memory_id] = item
        self.access_order.append(memory_id)
        
        if self.vector:
            stats['vector'] = {
                "total_vectors": len(self.vector.vectors),
                "total_items": len(self.vector.memory)
            }
        
        return stats


# ============================================
# 7. Memory Manager (Auto Management)
# ============================================

class MemoryManager:
    """
    مدیر خودکار حافظه
    
    - Auto-consolidation
    - Memory optimization
    - Intelligent caching
    """
    
    def __init__(
        self,
        memory_system: AdvancedMemorySystem,
        consolidate_interval: int = 3600,  # 1 hour
        verbose: bool = True
    ):
        self.memory_system = memory_system
        self.consolidate_interval = consolidate_interval
        self.verbose = verbose
        
        self.is_running = False
        self.task: Optional[asyncio.Task] = None
        
        logger.info("Memory Manager initialized")
    
    async def start(self):
        """شروع مدیریت خودکار"""
        if self.is_running:
            logger.warning("Memory Manager already running")
            return
        
        self.is_running = True
        self.task = asyncio.create_task(self._management_loop())
        
        logger.info("Memory Manager started")
    
    async def stop(self):
        """توقف مدیریت"""
        self.is_running = False
        
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        
        logger.info("Memory Manager stopped")
    
    async def _management_loop(self):
        """حلقه اصلی مدیریت"""
        while self.is_running:
            try:
                await asyncio.sleep(self.consolidate_interval)
                
                if self.verbose:
                    logger.info("Running memory consolidation...")
                
                # Consolidate
                await self.memory_system.consolidate()
                
                # Log stats
                if self.verbose:
                    stats = self.memory_system.get_stats()
                    logger.info(f"Memory stats: {json.dumps(stats, ensure_ascii=False, default=str)}")
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in memory management: {e}")


# ============================================
# 8. Episodic Memory (Events & Episodes)
# ============================================

@dataclass
class Episode:
    """یک اپیزود از تعامل"""
    id: str
    title: str
    events: List[Dict[str, Any]]
    start_time: datetime
    end_time: Optional[datetime] = None
    summary: Optional[str] = None
    importance: float = 1.0
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "title": self.title,
            "events": self.events,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "summary": self.summary,
            "importance": self.importance
        }


class EpisodicMemory:
    """
    حافظه اپیزودیک - ذخیره رویدادها و تجربیات
    """
    
    def __init__(self, verbose: bool = True):
        self.episodes: Dict[str, Episode] = {}
        self.current_episode: Optional[Episode] = None
        self.verbose = verbose
        
        logger.info("Episodic Memory initialized")
    
    def start_episode(self, title: str) -> str:
        """شروع یک اپیزود جدید"""
        episode_id = hashlib.sha256(
            f"{title}{datetime.now().isoformat()}".encode()
        ).hexdigest()
        
        self.current_episode = Episode(
            id=episode_id,
            title=title,
            events=[],
            start_time=datetime.now()
        )
        
        if self.verbose:
            logger.info(f"Started episode: {title}")
        
        return episode_id
    
    def add_event(self, event_type: str, data: Dict[str, Any]):
        """اضافه کردن رویداد به اپیزود جاری"""
        if not self.current_episode:
            logger.warning("No active episode")
            return
        
        event = {
            "type": event_type,
            "data": data,
            "timestamp": datetime.now().isoformat()
        }
        
        self.current_episode.events.append(event)
    
    def end_episode(self, summary: Optional[str] = None, importance: float = 1.0):
        """پایان اپیزود جاری"""
        if not self.current_episode:
            logger.warning("No active episode")
            return
        
        self.current_episode.end_time = datetime.now()
        self.current_episode.summary = summary
        self.current_episode.importance = importance
        
        # ذخیره
        self.episodes[self.current_episode.id] = self.current_episode
        
        if self.verbose:
            logger.info(f"Ended episode: {self.current_episode.title} ({len(self.current_episode.events)} events)")
        
        self.current_episode = None
    
    def get_episode(self, episode_id: str) -> Optional[Episode]:
        """دریافت یک اپیزود"""
        return self.episodes.get(episode_id)
    
    def search_episodes(
        self,
        query: str = None,
        min_importance: float = 0.0,
        limit: int = 10
    ) -> List[Episode]:
        """جستجو در اپیزودها"""
        results = []
        
        for episode in self.episodes.values():
            if episode.importance < min_importance:
                continue
            
            if query:
                query_lower = query.lower()
                if query_lower not in episode.title.lower():
                    if not episode.summary or query_lower not in episode.summary.lower():
                        continue
            
            results.append(episode)
        
        # مرتب‌سازی بر اساس اهمیت و زمان
        results.sort(key=lambda x: (x.importance, x.start_time), reverse=True)
        
        return results[:limit]
    
    def get_stats(self) -> Dict:
        """آمار اپیزودها"""
        return {
            "total_episodes": len(self.episodes),
            "active_episode": self.current_episode.title if self.current_episode else None,
            "total_events": sum(len(ep.events) for ep in self.episodes.values()),
            "avg_events_per_episode": (
                sum(len(ep.events) for ep in self.episodes.values()) / len(self.episodes)
                if self.episodes else 0
            )
        }


# ============================================
# 9. Example Usage
# ============================================

async def example_usage():
    """مثال استفاده از سیستم حافظه"""
    
    print("""
╔════════════════════════════════════════════════════════════╗
║  Dr.Saeeidi Agent - Memory System Demo
║  مالکیت فکری: دکتر علیرضا محمدباقری سعیدی
╚════════════════════════════════════════════════════════════╝
    """)
    
    # ساخت سیستم حافظه
    memory = AdvancedMemorySystem(
        enable_short_term=True,
        enable_long_term=True,
        enable_vector=False,  # بدون embedding function
        verbose=True
    )
    
    # اضافه کردن به حافظه
    print("\n1️⃣  Adding memories...")
    
    await memory.remember(
        "کاربر پرسید: هوش مصنوعی چیست?",
        importance=0.8,
        tags=["question", "ai"],
        metadata={"user_id": "user_123"}
    )
    
    await memory.remember(
        "پاسخ دادم: هوش مصنوعی شاخه‌ای از علوم کامپیوتر است",
        importance=0.9,
        tags=["answer", "ai"],
        metadata={"user_id": "user_123"}
    )
    
    await memory.remember(
        "کاربر از یادگیری ماشین پرسید",
        importance=0.7,
        tags=["question", "ml"]
    )
    
    # جستجو در حافظه
    print("\n2️⃣  Searching memories...")
    
    results = await memory.recall("هوش مصنوعی", top_k=3, search_mode="hybrid")
    
    print(f"\n📝 Found {len(results)} results:")
    for i, item in enumerate(results, 1):
        print(f"\n   {i}. {item.content}")
        print(f"      📅 {item.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"      ⭐ Importance: {item.importance}")
        print(f"      🏷️  Tags: {', '.join(item.tags)}")
    
    # آمار
    print("\n3️⃣  Memory Statistics:")
    stats = memory.get_stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
    
    # Episodic Memory
    print("\n4️⃣  Episodic Memory Demo:")
    
    episodic = EpisodicMemory()
    
    # شروع اپیزود
    ep_id = episodic.start_episode("گفتگو درباره AI")
    
    # اضافه کردن رویدادها
    episodic.add_event("user_message", {"content": "سلام"})
    episodic.add_event("agent_response", {"content": "سلام! چطور می‌تونم کمک کنم؟"})
    episodic.add_event("user_message", {"content": "درباره AI بگو"})
    
    # پایان اپیزود
    episodic.end_episode(
        summary="گفتگوی کوتاه درباره هوش مصنوعی",
        importance=0.8
    )
    
    # نمایش آمار
    ep_stats = episodic.get_stats()
    print(json.dumps(ep_stats, ensure_ascii=False, indent=2))
    
    print("\n✅ Memory System Demo Completed!")
    print("© دکتر علیرضا محمدباقری سعیدی\n")


# ============================================
# 10. Integration with Agent
# ============================================

class MemoryAwareAgent:
    """
    Agent با قابلیت حافظه
    
    این کلاس نشان می‌دهد چطور Agent می‌تواند از حافظه استفاده کند
    """
    
    def __init__(self, name: str, memory_system: AdvancedMemorySystem):
        self.name = name
        self.memory = memory_system
        self.episodic = EpisodicMemory()
        
        logger.info(f"Memory-Aware Agent '{name}' initialized")
    
    async def process_message(self, user_message: str, user_id: str = None) -> str:
        """پردازش پیام با استفاده از حافظه"""
        
        # 1. ذخیره پیام کاربر
        await self.memory.remember(
            f"User: {user_message}",
            importance=0.7,
            tags=["user_message"],
            metadata={"user_id": user_id}
        )
        
        # 2. جستجو در حافظه برای context
        relevant_memories = await self.memory.recall(
            user_message,
            top_k=3,
            search_mode="hybrid"
        )
        
        # 3. ساخت context از حافظه
        context = "\n".join([
            f"- {mem.content}" 
            for mem in relevant_memories
        ])
        
        # 4. تولید پاسخ (اینجا ساده است، بعداً با LLM)
        response = f"Based on context:\n{context}\n\nMy response to: {user_message}"
        
        # 5. ذخیره پاسخ
        await self.memory.remember(
            f"Agent: {response}",
            importance=0.8,
            tags=["agent_response"],
            metadata={"user_id": user_id}
        )
        
        return response
    
    async def start_conversation(self, title: str) -> str:
        """شروع یک گفتگو (episode)"""
        return self.episodic.start_episode(title)
    
    async def end_conversation(self, summary: str = None):
        """پایان گفتگو"""
        self.episodic.end_episode(summary=summary)


# ============================================
# Main
# ============================================

if __name__ == "__main__":
    asyncio.run(example_usage())


"""
============================================
پایان بسته 2: Advanced Memory System

فایل‌های ایجاد شده:
1. src/memory/base_memory.py - Base classes
2. src/memory/short_term_memory.py - STM
3. src/memory/long_term_memory.py - LTM
4. src/memory/vector_memory.py - Vector store
5. src/memory/episodic_memory.py - Episodes
6. src/memory/advanced_memory.py - Unified system

قابلیت‌ها:
✅ Short-term memory (fast, in-memory)
✅ Long-term memory (persistent)
✅ Vector memory (semantic search)
✅ Episodic memory (events)
✅ Unified memory system
✅ Auto-consolidation
✅ Memory manager
✅ Integration with agents

© دکتر علیرضا محمدباقری سعیدی
============================================
"""verbose:
            logger.debug(f"Added to short-term memory: {memory_id[:8]}...")
        
        return memory_id
    
    async def get(self, memory_id: str) -> Optional[MemoryItem]:
        """دریافت از حافظه"""
        item = self.memory.get(memory_id)
        
        if item:
            # بررسی expire
            if self._is_expired(item):
                await self.delete(memory_id)
                return None
            
            # آپدیت access info
            item.access_count += 1
            item.last_accessed = datetime.now()
            
            # بروزرسانی LRU
            if memory_id in self.access_order:
                self.access_order.remove(memory_id)
            self.access_order.append(memory_id)
        
        return item
    
    async def search(self, query: MemoryQuery) -> List[MemoryItem]:
        """جستجوی ساده در حافظه کوتاه‌مدت"""
        
        # پاک کردن expired items
        await self._cleanup_expired()
        
        results = []
        query_lower = query.query_text.lower()
        
        for item in self.memory.values():
            # فیلتر زمانی
            if query.time_range:
                start, end = query.time_range
                if not (start <= item.timestamp <= end):
                    continue
            
            # فیلتر importance
            if item.importance < query.min_importance:
                continue
            
            # جستجوی متنی ساده
            if query_lower in item.content.lower():
                results.append(item)
            
            # جستجو در tags
            elif any(tag in query_lower for tag in item.tags):
                results.append(item)
        
        # مرتب‌سازی بر اساس اهمیت و زمان
        results.sort(
            key=lambda x: (x.importance, x.timestamp),
            reverse=True
        )
        
        return results[:query.top_k]
    
    async def update(self, memory_id: str, **kwargs) -> bool:
        """آپدیت یک آیتم"""
        item = self.memory.get(memory_id)
        if not item:
            return False
        
        for key, value in kwargs.items():
            if hasattr(item, key):
                setattr(item, key, value)
        
        return True
    
    async def delete(self, memory_id: str) -> bool:
        """حذف از حافظه"""
        if memory_id in self.memory:
            del self.memory[memory_id]
            if memory_id in self.access_order:
                self.access_order.remove(memory_id)
            return True
        return False
    
    async def clear(self):
        """پاک کردن کل حافظه"""
        self.memory.clear()
        self.access_order.clear()
        logger.info("Short-term memory cleared")
    
    def get_stats(self) -> Dict:
        """آمار حافظه"""
        return {
            "total_items": len(self.memory),
            "max_items": self.max_items,
            "usage_percent": (len(self.memory) / self.max_items) * 100,
            "oldest_item": min(
                (item.timestamp for item in self.memory.values()),
                default=None
            ),
            "newest_item": max(
                (item.timestamp for item in self.memory.values()),
                default=None
            )
        }
    
    # Helper methods
    def _generate_id(self, content: str) -> str:
        """تولید ID یونیک"""
        timestamp = datetime.now().isoformat()
        data = f"{content}{timestamp}".encode()
        return hashlib.sha256(data).hexdigest()
    
    def _is_expired(self, item: MemoryItem) -> bool:
        """بررسی expire بودن"""
        age = datetime.now() - item.timestamp
        return age.total_seconds() > self.ttl_seconds
    
    async def _cleanup_expired(self):
        """پاک کردن آیتم‌های expire شده"""
        expired = [
            mid for mid, item in self.memory.items()
            if self._is_expired(item)
        ]
        for mid in expired:
            await self.delete(mid)
    
    async def _evict_oldest(self):
        """حذف قدیمی‌ترین آیتم (LRU)"""
        if self.access_order:
            oldest_id = self.access_order[0]
            await self.delete(oldest_id)


# ============================================
# 4. Long-Term Memory (Persistent)
# ============================================

class LongTermMemory(BaseMemory):
    """
    حافظه بلندمدت - ذخیره دائمی
    
    - Persistent storage
    - ظرفیت نامحدود
    - جستجوی پیشرفته
    """
    
    def __init__(
        self,
        storage_path: str = "./data/long_term_memory.json",
        auto_consolidate: bool = True,
        verbose: bool = True
    ):
        self.storage_path = storage_path
        self.auto_consolidate = auto_consolidate
        self.verbose = verbose
        
        self.memory: Dict[str, MemoryItem] = {}
        self.index: Dict[str, List[str]] = defaultdict(list)  # tag -> memory_ids
        
        # بارگذاری از دیسک
        self._load_from_disk()
        
        logger.info(f"Long-Term Memory initialized | Storage: {storage_path}")
    
    async def add(
        self,
        content: str,
        metadata: Dict = None,
        importance: float = 1.0,
        tags: List[str] = None,
        embedding: List[float] = None
    ) -> str:
        """اضافه کردن به حافظه بلندمدت"""
        
        memory_id = self._generate_id(content)
        
        item = MemoryItem(
            id=memory_id,
            content=content,
            metadata=metadata or {},
            importance=importance,
            tags=tags or [],
            embedding=embedding
        )
        
        self.memory[memory_id] = item
        
        # ایندکس کردن tags
        for tag in (tags or []):
            self.index[tag].append(memory_id)
        
        # ذخیره در دیسک
        await self._save_to_disk()
        
        if self.verbose:
            logger.debug(f"Added to long-term memory: {memory_id[:8]}...")
        
        return memory_id
    
    async def get(self, memory_id: str) -> Optional[MemoryItem]:
        """دریافت از حافظه"""
        item = self.memory.get(memory_id)
        
        if item:
            item.access_count += 1
            item.last_accessed = datetime.now()
            await self._save_to_disk()
        
        return item
    
    async def search(self, query: MemoryQuery) -> List[MemoryItem]:
        """جستجوی پیشرفته"""
        
        results = []
        query_lower = query.query_text.lower()
        
        for item in self.memory.values():
            score = 0.0
            
            # Text matching
            if query_lower in item.content.lower():
                score += 1.0
            
            # Tag matching
            tag_matches = sum(1 for tag in item.tags if tag in query_lower)
            score += tag_matches * 0.5
            
            # Metadata matching
            for key, value in query.filters.items():
                if item.metadata.get(key) == value:
                    score += 0.3
            
            # Importance bonus
            score *= item.importance
            
            # Time decay (newer = better)
            age_days = (datetime.now() - item.timestamp).days
            time_factor = 1.0 / (1.0 + age_days * 0.01)
            score *= time_factor
            
            if score > 0:
                results.append((score, item))
        
        # مرتب‌سازی بر اساس score
        results.sort(key=lambda x: x[0], reverse=True)
        
        return [item for score, item in results[:query.top_k]]
    
    async def update(self, memory_id: str, **kwargs) -> bool:
        """آپدیت آیتم"""
        item = self.memory.get(memory_id)
        if not item:
            return False
        
        for key, value in kwargs.items():
            if hasattr(item, key):
                setattr(item, key, value)
        
        await self._save_to_disk()
        return True
    
    async def delete(self, memory_id: str) -> bool:
        """حذف از حافظه"""
        if memory_id in self.memory:
            item = self.memory[memory_id]
            
            # حذف از index
            for tag in item.tags:
                if memory_id in self.index[tag]:
                    self.index[tag].remove(memory_id)
            
            del self.memory[memory_id]
            await self._save_to_disk()
            return True
        return False
    
    async def clear(self):
        """پاک کردن کل حافظه"""
        self.memory.clear()
        self.index.clear()
        await self._save_to_disk()
        logger.info("Long-term memory cleared")
    
    async def consolidate(self):
        """
        یکپارچه‌سازی حافظه
        - حذف آیتم‌های کم‌اهمیت
        - خلاصه‌سازی اطلاعات مشابه
        """
        if not self.auto_consolidate:
            return
        
        # حذف آیتم‌های کم‌بازدید قدیمی
        to_delete = []
        for mid, item in self.memory.items():
            age_days = (datetime.now() - item.timestamp).days
            if age_days > 90 and item.access_count < 3:
                to_delete.append(mid)
        
        for mid in to_delete:
            await self.delete(mid)
        
        if to_delete and self.verbose:
            logger.info(f"Consolidated {len(to_delete)} old memories")
        
        await self._save_to_disk()
    
    def get_stats(self) -> Dict:
        """آمار حافظه"""
        return {
            "total_items": len(self.memory),
            "total_tags": len(self.index),
            "avg_importance": sum(i.importance for i in self.memory.values()) / len(self.memory) if self.memory else 0,
            "oldest_item": min(
                (item.timestamp for item in self.memory.values()),
                default=None
            ),
            "most_accessed": max(
                self.memory.values(),
                key=lambda x: x.access_count,
                default=None
            )
        }
    
    # Persistence methods
    def _load_from_disk(self):
        """بارگذاری از فایل"""
        try:
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item_data in data:
                    item = MemoryItem.from_dict(item_data)
                    self.memory[item.id] = item
                    for tag in item.tags:
                        self.index[tag].append(item.id)
            
            if self.verbose:
                logger.info(f"Loaded {len(self.memory)} items from disk")
        except FileNotFoundError:
            logger.info("No existing memory file found, starting fresh")
        except Exception as e:
            logger.error(f"Error loading memory: {e}")
    
    async def _save_to_disk(self):
        """ذخیره در فایل"""
        try:
            import os
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            
            data = [item.to_dict() for item in self.memory.values()]
            
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving memory: {e}")
    
    def _generate_id(self, content: str) -> str:
        """تولید ID"""
        timestamp = datetime.now().isoformat()
        data = f"{content}{timestamp}".encode()
        return hashlib.sha256(data).hexdigest()


# ============================================
# 5. Vector Memory (Semantic Search)
# ============================================

class VectorMemory(BaseMemory):
    """
    حافظه برداری - جستجوی معنایی
    
    - استفاده از embeddings
    - جستجوی similarity
    - ChromaDB یا FAISS
    """
    
    def __init__(
        self,
        embedding_function: Optional[callable] = None,
        collection_name: str = "drsaeeidi_memory",
        verbose: bool = True
    ):
        self.embedding_function = embedding_function
        self.collection_name = collection_name
        self.verbose = verbose
        
        self.vectors: Dict[str, List[float]] = {}
        self.memory: Dict[str, MemoryItem] = {}
        
        logger.info(f"Vector Memory initialized | Collection: {collection_name}")
    
    async def add(
        self,
        content: str,
        metadata: Dict = None,
        embedding: List[float] = None,
        **kwargs
    ) -> str:
        """اضافه کردن با embedding"""
        
        memory_id = self._generate_id(content)
        
        # تولید embedding اگر نداریم
        if embedding is None and self.embedding_function:
            embedding = await self._get_embedding(content)
        
        item = MemoryItem(
            id=memory_id,
            content=content,
            metadata=metadata or {},
            embedding=embedding,
            **kwargs
        )
        
        self.memory[memory_id] = item
        if embedding:
            self.vectors[memory_id] = embedding
        
        if self.verbose:
            logger.debug(f"Added to vector memory: {memory_id[:8]}...")
        
        return memory_id
    
    async def get(self, memory_id: str) -> Optional[MemoryItem]:
        """دریافت آیتم"""
        return self.memory.get(memory_id)
    
    async def search(self, query: MemoryQuery) -> List[MemoryItem]:
        """جستجوی معنایی با similarity"""
        
        # تولید embedding برای query
        query_embedding = await self._get_embedding(query.query_text)
        
        if not query_embedding:
            return []
        
        # محاسبه similarity
        similarities = []
        for mid, vector in self.vectors.items():
            sim = self._cosine_similarity(query_embedding, vector)
            similarities.append((sim, mid))
        
        # مرتب‌سازی
        similarities.sort(reverse=True)
        
        # دریافت top-k
        results = []
        for sim, mid in similarities[:query.top_k]:
            item = self.memory.get(mid)
            if item:
                results.append(item)
        
        return results
    
    async def update(self, memory_id: str, **kwargs) -> bool:
        """آپدیت آیتم"""
        item = self.memory.get(memory_id)
        if not item:
            return False
        
        for key, value in kwargs.items():
            if hasattr(item, key):
                setattr(item, key, value)
        
        # اگر content تغییر کرد، embedding را دوباره محاسبه کن
        if 'content' in kwargs and self.embedding_function:
            new_embedding = await self._get_embedding(kwargs['content'])
            item.embedding = new_embedding
            self.vectors[memory_id] = new_embedding
        
        return True
    
    async def delete(self, memory_id: str) -> bool:
        """حذف آیتم"""
        if memory_id in self.memory:
            del self.memory[memory_id]
            if memory_id in self.vectors:
                del self.vectors[memory_id]
            return True
        return False
    
    async def clear(self):
        """پاک کردن حافظه"""
        self.memory.clear()
        self.vectors.clear()
        logger.info("Vector memory cleared")
    
    # Helper methods
    async def _get_embedding(self, text: str) -> Optional[List[float]]:
        """تولید embedding"""
        if not self.embedding_function:
            return None
        
        try:
            if asyncio.iscoroutinefunction(self.embedding_function):
                return await self.embedding_function(text)
            else:
                return self.embedding_function(text)
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None
    
    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """محاسبه cosine similarity"""
        if not vec1 or not vec2:
            return 0.0
        
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0
        
        return float(dot_product / (norm_v1 * norm_v2))
    
    def _generate_id(self, content: str) -> str:
        """تولید ID"""
        data = f"{content}{datetime.now().isoformat()}".encode()
        return hashlib.sha256(data).hexdigest()


# ============================================
# 6. Unified Memory System
# ============================================

class AdvancedMemorySystem:
    """
    سیستم حافظه یکپارچه - ترکیب همه انواع حافظه
    
    مالکیت فکری: دکتر علیرضا محمدباقری سعیدی
    """
    
    def __init__(
        self,
        embedding_function: Optional[callable] = None,
        enable_short_term: bool = True,
        enable_long_term: bool = True,
        enable_vector: bool = True,
        verbose: bool = True
    ):
        self.verbose = verbose
        
        # Initialize memory systems
        self.short_term = ShortTermMemory(verbose=verbose) if enable_short_term else None
        self.long_term = LongTermMemory(verbose=verbose) if enable_long_term else None
        self.vector = VectorMemory(embedding_function=embedding_function, verbose=verbose) if enable_vector else None
        
        logger.info(f"""
╔════════════════════════════════════════════════════════════╗
║  Advanced Memory System Initialized
║  Owner: دکتر علیرضا محمدباقری سعیدی
║  Short-term: {enable_short_term}
║  Long-term: {enable_long_term}
║  Vector: {enable_vector}
╚════════════════════════════════════════════════════════════╝
        """)
    
    async def remember(
        self,
        content: str,
        importance: float = 1.0,
        persist: bool = True,
        **kwargs
    ) -> Dict[str, str]:
        """
        ذخیره در حافظه
        
        - همیشه در short-term
        - اگر مهم باشد در long-term
        - اگر embedding داشته باشیم در vector
        """
        results = {}
        
        # Short-term (همیشه)
        if self.short_term:
            st_id = await self.short_term.add(content, importance=importance, **kwargs)
            results['short_term'] = st_id
        
        # Long-term (اگر مهم باشد یا persist=True)
        if self.long_term and (importance > 0.7 or persist):
            lt_id = await self.long_term.add(content, importance=importance, **kwargs)
            results['long_term'] = lt_id
        
        # Vector (برای جستجوی معنایی)
        if self.vector:
            v_id = await self.vector.add(content, **kwargs)
            results['vector'] = v_id
        
        return results
    
    async def recall(
        self,
        query_text: str,
        top_k: int = 5,
        search_mode: str = "hybrid"
    ) -> List[MemoryItem]:
        """
        بازیابی از حافظه
        
        Modes:
        - fast: فقط short-term
        - semantic: فقط vector search
        - comprehensive: فقط long-term
        - hybrid: ترکیب همه (پیشنهادی)
        """
        
        query = MemoryQuery(query_text=query_text, top_k=top_k)
        results = []
        
        if search_mode == "fast" and self.short_term:
            results = await self.short_term.search(query)
        
        elif search_mode == "semantic" and self.vector:
            results = await self.vector.search(query)
        
        elif search_mode == "comprehensive" and self.long_term:
            results = await self.long_term.search(query)
        
        elif search_mode == "hybrid":
            # جمع‌آوری از همه منابع
            all_results = []
            
            if self.short_term:
                st_results = await self.short_term.search(query)
                all_results.extend([(2.0, r) for r in st_results])  # وزن بیشتر
            
            if self.vector:
                v_results = await self.vector.search(query)
                all_results.extend([(1.5, r) for r in v_results])
            
            if self.long_term:
                lt_results = await self.long_term.search(query)
                all_results.extend([(1.0, r) for r in lt_results])
            
            # حذف تکراری و مرتب‌سازی
            seen = set()
            unique_results = []
            for weight, item in sorted(all_results, key=lambda x: x[0], reverse=True):
                if item.id not in seen:
                    seen.add(item.id)
                    unique_results.append(item)
            
            results = unique_results[:top_k]
        
        return results
    
    async def forget(self, memory_id: str, memory_type: str = "all") -> bool:
        """حذف از حافظه"""
        success = False
        
        if memory_type in ["all", "short_term"] and self.short_term:
            success |= await self.short_term.delete(memory_id)
        
        if memory_type in ["all", "long_term"] and self.long_term:
            success |= await self.long_term.delete(memory_id)
        
        if memory_type in ["all", "vector"] and self.vector:
            success |= await self.vector.delete(memory_id)
        
        return success
    
    async def consolidate(self):
        """یکپارچه‌سازی حافظه‌ها"""
        if self.long_term:
            await self.long_term.consolidate()
    
    def get_stats(self) -> Dict:
        """آمار کلی حافظه"""
        stats = {
            "owner": "دکتر علیرضا محمدباقری سعیدی",
            "timestamp": datetime.now().isoformat()
        }
        
        if self.short_term:
            stats['short_term'] = self.short_term.get_stats()
        
        if self.long_term:
            stats['long_term'] = self.long_term.get_stats()
        
        if self.
"""
============================================
📦 بسته 1: Core Agent System
Dr.Saeeidi Agent - سیستم هسته اصلی
مالکیت فکری: دکتر علیرضا محمدباقری سعیدی
Brand: drsaeeidi agent
============================================
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import asyncio
import json
from loguru import logger
import uuid


# ============================================
# 1. Agent States & Context
# ============================================

class AgentState(Enum):
    """وضعیت‌های مختلف Agent"""
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    REFLECTING = "reflecting"
    PLANNING = "planning"
    ERROR = "error"
    COMPLETED = "completed"


@dataclass
class AgentContext:
    """Context مدیریت اطلاعات جلسه"""
    session_id: str
    user_id: Optional[str] = None
    conversation_history: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    
    def add_message(self, role: str, content: str):
        """اضافه کردن پیام به تاریخچه"""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
    
    def get_recent_history(self, n: int = 5) -> List[Dict]:
        """دریافت n پیام آخر"""
        return self.conversation_history[-n:]
    
    def to_dict(self) -> Dict:
        """تبدیل به dictionary"""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "conversation_history": self.conversation_history,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat()
        }


@dataclass
class AgentAction:
    """اکشن که Agent باید انجام دهد"""
    tool_name: str
    tool_input: Dict[str, Any]
    reasoning: str
    confidence: float = 1.0
    
    def to_dict(self) -> Dict:
        return {
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "reasoning": self.reasoning,
            "confidence": self.confidence
        }


@dataclass
class AgentObservation:
    """نتیجه اجرای یک اکشن"""
    action: AgentAction
    result: Any
    success: bool
    error: Optional[str] = None
    execution_time: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "action": self.action.to_dict(),
            "result": str(self.result),
            "success": self.success,
            "error": self.error,
            "execution_time": self.execution_time
        }


# ============================================
# 2. Base Agent Class
# ============================================

class BaseAgent:
    """
    کلاس پایه برای تمام Agent‌ها
    
    این کلاس شامل قابلیت‌های اساسی است که همه Agent‌ها نیاز دارند.
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        max_iterations: int = 10,
        verbose: bool = True
    ):
        self.name = name
        self.description = description
        self.max_iterations = max_iterations
        self.verbose = verbose
        
        self.state = AgentState.IDLE
        self.context: Optional[AgentContext] = None
        self.tools: Dict[str, Callable] = {}
        self.iteration_count = 0
        
        logger.info(f"Agent '{name}' initialized | Owner: دکتر علیرضا محمدباقری سعیدی")
    
    def register_tool(self, name: str, func: Callable, description: str = ""):
        """ثبت یک tool جدید"""
        self.tools[name] = {
            "function": func,
            "description": description
        }
        if self.verbose:
            logger.info(f"Tool '{name}' registered to agent '{self.name}'")
    
    def get_available_tools(self) -> List[Dict[str, str]]:
        """دریافت لیست ابزارهای موجود"""
        return [
            {
                "name": name,
                "description": tool["description"]
            }
            for name, tool in self.tools.items()
        ]
    
    async def execute_tool(self, action: AgentAction) -> AgentObservation:
        """اجرای یک tool"""
        start_time = asyncio.get_event_loop().time()
        
        try:
            if action.tool_name not in self.tools:
                raise ValueError(f"Tool '{action.tool_name}' not found")
            
            tool = self.tools[action.tool_name]
            func = tool["function"]
            
            # اجرای tool
            if asyncio.iscoroutinefunction(func):
                result = await func(**action.tool_input)
            else:
                result = func(**action.tool_input)
            
            execution_time = asyncio.get_event_loop().time() - start_time
            
            return AgentObservation(
                action=action,
                result=result,
                success=True,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = asyncio.get_event_loop().time() - start_time
            logger.error(f"Tool execution failed: {e}")
            
            return AgentObservation(
                action=action,
                result=None,
                success=False,
                error=str(e),
                execution_time=execution_time
            )
    
    def reset(self):
        """ریست کردن Agent"""
        self.state = AgentState.IDLE
        self.iteration_count = 0
        if self.verbose:
            logger.info(f"Agent '{self.name}' reset")


# ============================================
# 3. ReAct Agent (Reasoning + Acting)
# ============================================

class ReActAgent(BaseAgent):
    """
    Agent با الگوی ReAct (Reasoning + Acting)
    
    این Agent می‌تواند:
    1. فکر کند (Thought)
    2. عمل کند (Action)
    3. مشاهده کند (Observation)
    4. به طور مکرر این چرخه را تکرار کند
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        llm_client: Any,  # LLM client (بعداً اضافه می‌شود)
        max_iterations: int = 10,
        verbose: bool = True
    ):
        super().__init__(name, description, max_iterations, verbose)
        self.llm_client = llm_client
        self.thought_history: List[str] = []
        self.action_history: List[AgentAction] = []
        self.observation_history: List[AgentObservation] = []
    
    async def think(self, query: str, context: AgentContext) -> str:
        """مرحله تفکر - Agent درباره مسئله فکر می‌کند"""
        self.state = AgentState.THINKING
        
        # ساخت prompt برای LLM
        prompt = self._build_thought_prompt(query, context)
        
        # دریافت thought از LLM
        thought = await self._get_llm_response(prompt)
        
        self.thought_history.append(thought)
        
        if self.verbose:
            logger.info(f"💭 Thought: {thought}")
        
        return thought
    
    async def decide_action(self, thought: str) -> Optional[AgentAction]:
        """تصمیم‌گیری برای اکشن بعدی"""
        self.state = AgentState.PLANNING
        
        # ساخت prompt برای تصمیم‌گیری
        prompt = self._build_action_prompt(thought)
        
        # دریافت action از LLM
        action_str = await self._get_llm_response(prompt)
        
        # Parse کردن action
        action = self._parse_action(action_str)
        
        if action:
            self.action_history.append(action)
            
            if self.verbose:
                logger.info(f"🎯 Action: {action.tool_name} | Reasoning: {action.reasoning}")
        
        return action
    
    async def act(self, action: AgentAction) -> AgentObservation:
        """اجرای اکشن"""
        self.state = AgentState.ACTING
        
        observation = await self.execute_tool(action)
        self.observation_history.append(observation)
        
        if self.verbose:
            status = "✅" if observation.success else "❌"
            logger.info(f"{status} Observation: {observation.result}")
        
        return observation
    
    async def reflect(self, observation: AgentObservation) -> str:
        """بازتاب و تحلیل نتیجه"""
        self.state = AgentState.REFLECTING
        
        prompt = self._build_reflection_prompt(observation)
        reflection = await self._get_llm_response(prompt)
        
        if self.verbose:
            logger.info(f"🤔 Reflection: {reflection}")
        
        return reflection
    
    async def run(self, query: str, context: Optional[AgentContext] = None) -> Dict[str, Any]:
        """
        اجرای کامل Agent با چرخه ReAct
        
        Args:
            query: سوال یا task کاربر
            context: Context جلسه
            
        Returns:
            نتیجه نهایی
        """
        # مقداردهی اولیه
        if context is None:
            context = AgentContext(
                session_id=str(uuid.uuid4()),
                user_id=None
            )
        
        self.context = context
        self.reset()
        
        logger.info(f"""
╔════════════════════════════════════════════════════════════╗
║  Agent Starting: {self.name}
║  Owner: دکتر علیرضا محمدباقری سعیدی
║  Query: {query}
╚════════════════════════════════════════════════════════════╝
        """)
        
        context.add_message("user", query)
        final_answer = None
        
        # چرخه اصلی ReAct
        while self.iteration_count < self.max_iterations:
            self.iteration_count += 1
            
            if self.verbose:
                logger.info(f"\n🔄 Iteration {self.iteration_count}/{self.max_iterations}")
            
            try:
                # 1. فکر کردن
                thought = await self.think(query, context)
                
                # بررسی اینکه آیا به جواب نهایی رسیدیم
                if self._is_final_answer(thought):
                    final_answer = self._extract_final_answer(thought)
                    break
                
                # 2. تصمیم‌گیری برای action
                action = await self.decide_action(thought)
                
                if action is None:
                    logger.warning("No action decided, stopping...")
                    break
                
                # 3. اجرای action
                observation = await self.act(action)
                
                # 4. بازتاب روی نتیجه
                reflection = await self.reflect(observation)
                
                # اضافه کردن به context
                context.add_message("assistant", thought)
                context.add_message("observation", str(observation.result))
                
            except Exception as e:
                logger.error(f"Error in iteration {self.iteration_count}: {e}")
                self.state = AgentState.ERROR
                break
        
        # نتیجه نهایی
        self.state = AgentState.COMPLETED
        
        result = {
            "query": query,
            "final_answer": final_answer,
            "iterations": self.iteration_count,
            "thoughts": self.thought_history,
            "actions": [a.to_dict() for a in self.action_history],
            "observations": [o.to_dict() for o in self.observation_history],
            "context": context.to_dict(),
            "agent_name": self.name,
            "owner": "دکتر علیرضا محمدباقری سعیدی"
        }
        
        if self.verbose:
            logger.success(f"✨ Agent completed in {self.iteration_count} iterations")
        
        return result
    
    # Helper methods
    def _build_thought_prompt(self, query: str, context: AgentContext) -> str:
        """ساخت prompt برای مرحله فکر کردن"""
        history = context.get_recent_history(5)
        tools_desc = self.get_available_tools()
        
        prompt = f"""You are {self.name}: {self.description}

Query: {query}

Recent conversation history:
{json.dumps(history, ensure_ascii=False, indent=2)}

Available tools:
{json.dumps(tools_desc, ensure_ascii=False, indent=2)}

Think step by step about how to answer this query.
What is your thought process?"""
        
        return prompt
    
    def _build_action_prompt(self, thought: str) -> str:
        """ساخت prompt برای تصمیم‌گیری action"""
        tools_desc = self.get_available_tools()
        
        prompt = f"""Based on this thought:
{thought}

Available tools:
{json.dumps(tools_desc, ensure_ascii=False, indent=2)}

Decide on the next action. Return in JSON format:
{{
    "tool_name": "name_of_tool",
    "tool_input": {{"param": "value"}},
    "reasoning": "why this action"
}}

If no action needed, return: {{"tool_name": "final_answer", "tool_input": {{"answer": "your answer"}}}}
"""
        return prompt
    
    def _build_reflection_prompt(self, observation: AgentObservation) -> str:
        """ساخت prompt برای بازتاب"""
        prompt = f"""You executed: {observation.action.tool_name}
Result: {observation.result}
Success: {observation.success}

Reflect on this result. What did you learn? Should you continue or do you have the final answer?"""
        
        return prompt
    
    async def _get_llm_response(self, prompt: str) -> str:
        """دریافت پاسخ از LLM"""
        # این قسمت در بسته 4 (LLM Integration) کامل می‌شود
        # فعلاً یک placeholder است
        if hasattr(self.llm_client, 'generate'):
            return await self.llm_client.generate(prompt)
        else:
            return "LLM response placeholder"
    
    def _parse_action(self, action_str: str) -> Optional[AgentAction]:
        """Parse کردن action از string"""
        try:
            # حذف markdown code blocks
            action_str = action_str.strip()
            if action_str.startswith("```"):
                action_str = action_str.split("```")[1]
                if action_str.startswith("json"):
                    action_str = action_str[4:]
            
            action_dict = json.loads(action_str)
            
            return AgentAction(
                tool_name=action_dict["tool_name"],
                tool_input=action_dict.get("tool_input", {}),
                reasoning=action_dict.get("reasoning", ""),
                confidence=action_dict.get("confidence", 1.0)
            )
        except Exception as e:
            logger.error(f"Failed to parse action: {e}")
            return None
    
    def _is_final_answer(self, thought: str) -> bool:
        """بررسی اینکه آیا به جواب نهایی رسیدیم"""
        keywords = ["final answer", "جواب نهایی", "conclusion", "نتیجه"]
        return any(kw in thought.lower() for kw in keywords)
    
    def _extract_final_answer(self, thought: str) -> str:
        """استخراج جواب نهایی از thought"""
        # این را می‌توان پیچیده‌تر کرد
        return thought


# ============================================
# 4. Agent Orchestrator
# ============================================

class AgentOrchestrator:
    """
    مدیریت و هماهنگی چندین Agent
    """
    
    def __init__(self, verbose: bool = True):
        self.agents: Dict[str, BaseAgent] = {}
        self.verbose = verbose
        
        logger.info("Agent Orchestrator initialized | دکتر علیرضا محمدباقری سعیدی")
    
    def register_agent(self, agent: BaseAgent):
        """ثبت یک Agent جدید"""
        self.agents[agent.name] = agent
        if self.verbose:
            logger.info(f"Agent '{agent.name}' registered in orchestrator")
    
    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """دریافت یک Agent"""
        return self.agents.get(name)
    
    def list_agents(self) -> List[Dict[str, str]]:
        """لیست تمام Agent‌ها"""
        return [
            {
                "name": agent.name,
                "description": agent.description,
                "state": agent.state.value
            }
            for agent in self.agents.values()
        ]
    
    async def route_query(self, query: str, context: Optional[AgentContext] = None) -> Dict[str, Any]:
        """
        مسیریابی query به Agent مناسب
        """
        # در آینده می‌توانیم از LLM برای انتخاب Agent استفاده کنیم
        # فعلاً از اولین Agent استفاده می‌کنیم
        
        if not self.agents:
            raise ValueError("No agents registered")
        
        # انتخاب Agent
        agent = list(self.agents.values())[0]
        
        if self.verbose:
            logger.info(f"Query routed to agent: {agent.name}")
        
        # اجرای Agent
        result = await agent.run(query, context)
        
        return result


# ============================================
# مثال استفاده
# ============================================

async def example_usage():
    """مثال استفاده از Core Agent System"""
    
    # ساخت Agent
    agent = ReActAgent(
        name="General Assistant",
        description="A helpful assistant that can use various tools",
        llm_client=None,  # بعداً اضافه می‌شود
        max_iterations=5,
        verbose=True
    )
    
    # ثبت Tools (فعلاً dummy)
    def calculator(operation: str, a: float, b: float) -> float:
        """ماشین حساب ساده"""
        if operation == "add":
            return a + b
        elif operation == "subtract":
            return a - b
        elif operation == "multiply":
            return a * b
        elif operation == "divide":
            return a / b if b != 0 else "Error: Division by zero"
        return "Error: Unknown operation"
    
    agent.register_tool(
        "calculator",
        calculator,
        "Perform basic arithmetic operations"
    )
    
    # اجرای Agent
    result = await agent.run("محاسبه 15 ضربدر 7")
    
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(example_usage())


"""
============================================
پایان بسته 1: Core Agent System
© دکتر علیرضا محمدباقری سعیدی
============================================
"""
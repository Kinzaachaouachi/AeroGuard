# AeroGuard — Interactive Frontend Prototype

## 1. Objective

Build a polished, fully interactive frontend prototype for **AeroGuard**, an AI-powered multidisciplinary aircraft structural design and optimization platform.

The purpose is to demonstrate the complete user journey, from describing an aircraft component to receiving engineering optimization results and proceeding to 3D modeling.

This is a frontend-only prototype. Use simulated data and mock services. Do not implement actual LLMs, RAG, agent orchestration, engineering solvers, CAD generation or backend APIs.

The frontend architecture must nevertheless be designed so these services can be integrated later.

## 2. Technology

- React
- Vite
- TypeScript
- Tailwind CSS
- React Router
- Lucide React icons
- Reusable component architecture

For charts, use a suitable React charting library.

For 3D previews, use Three.js with React Three Fiber if practical. Include a real interactive 3D demonstration model rather than a static image wherever possible.

First inspect the existing repository and its AGENTS.md instructions. Respect the existing architecture and dependencies. Do not unnecessarily replace existing project configuration.

## 3. Design direction

Create a premium aerospace engineering interface.

Visual identity:
- Dark navy / deep blue background.
- Electric blue accents.
- Subtle cyan highlights.
- Green for successful validation.
- Modern technical typography.
- Glass-like panels used sparingly.
- Fine borders, subtle gradients and restrained animations.
- Professional aerospace engineering aesthetic.

Avoid:
- Generic SaaS dashboard templates.
- Excessive gradients and glowing effects.
- Oversized cards.
- Excessive whitespace.
- Cartoon-like AI illustrations.
- Cluttered interfaces.

The application should feel like professional aircraft engineering software combined with an advanced AI research platform.

Make the interface responsive, prioritizing desktop screens.

## 4. Application navigation

Create a persistent sidebar with:

1. Dashboard
2. New Design
3. My Projects
4. Knowledge Base
5. Settings

Include:
- AeroGuard logo and identity.
- User profile.
- System status indicator.
- Application version.

## 5. Screen 1 — Dashboard

The dashboard should include:

- Welcome section.
- New Design button.
- Active projects.
- Recent designs.
- Project status indicators.
- Recent activity.
- Design statistics.

Use realistic sample data.

The New Design button must navigate to the design creation workflow.

## 6. Screen 2 — New Design / Requirements Conversation

This is one of the most important screens.

The user must be able to define an aircraft component design through three input modalities:

### A. Text
A conversational interface where the user describes:
- Component type.
- Design objectives.
- Operating conditions.
- Performance requirements.
- Constraints.

### B. Images
Allow uploading reference images, sketches and technical drawings.

Display uploaded images with previews and removal controls.

### C. Numerical specifications
Provide structured fields for:
- Dimensions.
- Material preferences.
- Applied loads.
- Maximum allowable stress.
- Weight constraints.
- Manufacturing constraints.

### AI chatbot

Create a simulated conversational AI assistant.

The assistant must:
- Ask relevant follow-up questions.
- Identify missing requirements.
- Clarify ambiguous information.
- Summarize the engineering requirements.
- Allow the user to modify answers.
- Produce a structured requirements summary.

The conversation should be interactive, with predefined intelligent responses based on the user's inputs.

Do not simply display a static conversation.

### Confirmation

Once the requirements are sufficiently complete, display a confirmation step.

The user must explicitly approve the requirements before proceeding.

After confirmation, navigate to the Agentic Workflow screen.

## 7. Screen 3 — Live Agentic Workflow

This screen demonstrates the central AeroGuard concept.

Display a live workflow with specialized agents:

- Requirements Agent
- Knowledge Retrieval / RAG
- Structures Agent
- Aerodynamics Agent
- Materials Agent
- Optimization Agent
- Validation Agent

Each agent must have:
- Status: Pending, Running, Completed or Failed.
- Current activity.
- Start and completion indicators.
- Expandable details.
- Generated output or findings.

### Agent communication

Create a dedicated communication panel displaying simulated events.

Examples:
- Requirements Agent completed requirements normalization.
- RAG retrieved relevant structural engineering references.
- Structures Agent established preliminary load cases.
- Materials Agent evaluated candidate materials.
- Optimization Agent started structural optimization.
- Validation Agent checked design constraints.

Make the workflow progress automatically through predefined stages.

Include:
- Progress indicator.
- Execution timeline.
- Agent activity feed.
- Current workflow status.
- Expandable agent details.

Allow the user to inspect completed agent outputs.

Important: Make it clear that all agent activity is simulated in this prototype.

## 8. Screen 4 — Engineering Results

After the workflow completes, navigate to a results screen.

Display:

### Design overview
- Component name.
- Design objective.
- Selected material.
- Structural configuration.

### Engineering metrics
- Mass.
- Maximum stress.
- Maximum deformation.
- Safety factor.
- Optimization improvement.

### Visualizations
- Optimization progress chart.
- Stress distribution visualization (simulated).
- Design comparison.
- Before/after comparison.

### Technical results
- Optimized dimensions.
- Material properties.
- Structural configuration.
- Validation checklist.
- Engineering references.

Use realistic illustrative sample data and clearly label it as simulated.

### Main action

Display a prominent action:

"Proceed to 3D Modeling"

Also provide:
- Download Results.
- View Requirements.
- View Agent Reports.

The 3D modeling stage must only begin when the user explicitly clicks the button.

## 9. Screen 5 — 3D Modeling Studio

This screen demonstrates the future 3D generation capability.

Include:
- Large interactive 3D viewport.
- Rotate, zoom and pan controls.
- Grid and axis indicators.
- Component hierarchy.
- Model properties.
- Dimensions and material information.
- Display modes: solid, wireframe and mesh.
- Export controls (simulated).

Use Three.js / React Three Fiber to display an actual procedural 3D structural component.

For the initial demonstration, create a parametric-looking aircraft wing rib with:
- Outer profile.
- Spar openings.
- Lightening holes.
- Structural features.

Allow basic interaction with the model.

Clearly distinguish this illustrative model from an engineering-validated CAD model. Do not claim that the prototype generates actual validated CAD geometry.

## 10. Screen 6 — My Projects

Include:
- Project list.
- Search.
- Filters.
- Status.
- Creation date.
- Component type.
- Project details.

Allow users to reopen previously completed demonstration projects.

## 11. Screen 7 — Knowledge Base

Create a visual representation of the AeroGuard knowledge base.

Include:
- Document list.
- Categories.
- Search.
- Source metadata.
- Document preview interface.
- Reference types (research papers, technical manuals, standards).

Use mock records. Do not implement actual RAG.

## 12. Interactions and user journey

The most important requirement is that the prototype demonstrates one complete working journey:

Dashboard
→ New Design
→ User enters text, images and specifications
→ AI chatbot clarifies requirements
→ User confirms requirements
→ Live agentic workflow
→ Results screen
→ User selects Proceed to 3D Modeling
→ Interactive 3D Studio

All navigation, buttons, forms, tabs, dialogs, filters and interactions must work.

Persist demonstration projects and their progress using localStorage.

Include a Reset Demo option.

The workflow must be repeatable.

Provide realistic loading states and transitions, but do not introduce arbitrary long delays.

## 13. Architecture and code quality

Organize the frontend into reusable modules.

Suggested structure:

src/
  app/
  components/
  layouts/
  pages/
    Dashboard/
    NewDesign/
    AgenticWorkflow/
    Results/
    ModelingStudio/
    Projects/
    KnowledgeBase/
    Settings/
  features/
    requirements/
    conversation/
    agents/
    optimization/
    modeling/
  services/
    mock/
  hooks/
  types/
  data/
  utils/

Create TypeScript interfaces for:
- DesignProject
- DesignRequirements
- Agent
- AgentEvent
- EngineeringResults
- ModelSpecification

Use a centralized mock service layer so simulated data can later be replaced with real backend services.

Do not mix mock data directly into presentation components.

## 14. Development procedure

Work in stages:

1. Inspect the existing repository.
2. Establish the frontend architecture.
3. Implement application layout and navigation.
4. Implement the complete design requirements workflow.
5. Implement the agentic workflow simulation.
6. Implement engineering results.
7. Implement the 3D modeling studio.
8. Implement projects and knowledge base.
9. Test the complete user journey.
10. Fix errors and polish the UI.

Do not stop after creating a static dashboard.

## 15. Acceptance criteria

The prototype is complete only when:

- Every screen is accessible.
- The entire user journey works.
- The chatbot responds interactively.
- Requirements can be entered and edited.
- Image uploads show previews.
- Numerical inputs are functional.
- Confirmation triggers the workflow.
- Agents progress through simulated states.
- Agent details and communications are inspectable.
- Results display realistic illustrative metrics.
- The user can explicitly proceed to 3D modeling.
- The 3D model can be rotated and inspected.
- Projects persist across refreshes.
- No major console errors exist.
- The frontend builds successfully.

At completion, provide a concise implementation report, including completed features, project structure, commands to run the application, verification results and known limitations.

**Final instruction:** Prioritize the complete user journey and interface quality over adding unnecessary features. AeroGuard should feel like a coherent aerospace engineering product, not a collection of disconnected dashboard pages.
import React from 'react';
import { createRoot } from 'react-dom/client';
import Objective6Workspace from './Objective6Workspace.jsx';
import '../../style.css';
import '../../shared/styles/tokens.css';
createRoot(document.getElementById('root')).render(<main className="page-content"><Objective6Workspace/></main>);

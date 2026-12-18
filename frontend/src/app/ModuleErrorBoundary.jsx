import React from 'react';
import { ErrorMessage } from '../shared/components/index.js';

export default class ModuleErrorBoundary extends React.Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error, info) {
    console.error(`${this.props.moduleName} render failed`, error, info.componentStack);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return <section className="module-render-failure">
      <ErrorMessage text={`${this.props.moduleName} could not be displayed. The rest of AEROguard is still available.`}/>
      <button className="button-outline" type="button" onClick={() => this.setState({ failed: false })}>Try again</button>
    </section>;
  }
}

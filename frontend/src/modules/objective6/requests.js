import { api, apiBlob } from '../../shared/api/client.js';
import { reportPath } from './workflow.js';
export const objective6Requests={
 status:options=>api('/objective6/status',options),
 data:options=>api('/objective6/data',options),
 action:(action,params={},options={})=>api('/objective6/action',{...options,method:'POST',timeoutMs:190000,body:JSON.stringify({action,...params})}),
 report:(kind,token)=>apiBlob(reportPath(kind,token))
};
